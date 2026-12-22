#[path = "support/cli.rs"]
mod cli;
use cli::{run_cli, run_cli_no_input};
mod support;

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;

use g0_ir::backends::rust;
use g0_ir::emitters::dot;
use g0_ir::serialization::json;
use g0_ir::validation::format_validation_error;
use g0_ir::{
    DType, FileWeightResolver, Graph, JsonError, LinearQuantization, Operation, Quantization,
    QuantizationGranularity, QuantizationScheme, QuantizedStorageDType, TensorData, TensorType,
    ValidationError, ValueId, WeightPackageBuilder, WeightResolver, WeightStorageDType,
};

const MLP_V1_JSON: &str = include_str!("fixtures/mlp_v1.g0-ir.json");
const CONSTANT_V2_JSON: &str = include_str!("fixtures/constant_v2.g0-ir.json");
const CONSTANT_V3_JSON: &str = include_str!("fixtures/constant_v3.g0-ir.json");
const MLP_LEGACY_JSON: &str = include_str!("fixtures/mlp_legacy.g0-ir.json");
const UNSUPPORTED_VERSION_JSON: &str = include_str!("fixtures/unsupported_version.g0-ir.json");
const UNKNOWN_OPERATION_JSON: &str = include_str!("fixtures/unknown_operation.g0-ir.json");
const UNKNOWN_DTYPE_JSON: &str = include_str!("fixtures/unknown_dtype.g0-ir.json");
const BAD_REFERENCE_JSON: &str = include_str!("fixtures/bad_reference.g0-ir.json");
const INVALID_MATMUL_SHAPE_JSON: &str = include_str!("fixtures/invalid_matmul_shape.g0-ir.json");
const NON_CONTIGUOUS_VALUE_ID_JSON: &str =
    include_str!("fixtures/non_contiguous_value_id.g0-ir.json");
const NON_CONTIGUOUS_NODE_ID_JSON: &str =
    include_str!("fixtures/non_contiguous_node_id.g0-ir.json");
const UNKNOWN_PRODUCER_NODE_JSON: &str = include_str!("fixtures/unknown_producer_node.g0-ir.json");
const MISSING_NAME_JSON: &str = include_str!("fixtures/missing_name.g0-ir.json");
const MALFORMED_JSON: &str = include_str!("fixtures/malformed_json.g0-ir.json");
const EXECUTION_MLP_JSON: &str = include_str!("fixtures/execution_mlp.g0-ir.json");

// clarifies: REQ-GRA-002
#[test]
fn validates_serializes_and_visualizes_mlp_graph() {
    let (graph, y) = mlp_graph();

    graph.validate().unwrap();
    assert_eq!(graph.tensor(y).unwrap().shape, vec![1, 128]);

    let serialized = json::to_json(&graph);
    assert!(serialized.starts_with("{\"format_version\":4,\"opset_version\":1,"));
    assert!(serialized.contains("\"operation\":\"Softmax\""));
    assert!(serialized.contains("\"shape\":[1,128]"));

    let parsed = json::from_json(&serialized).unwrap();
    parsed.validate().unwrap();
    assert_eq!(parsed, graph);
    assert_eq!(json::to_json(&parsed), serialized);

    let rendered = dot::to_dot(&graph);
    assert!(rendered.contains("MatMul"));
    assert!(rendered.contains("Softmax"));
    assert!(rendered.contains("out"));

    assert!(matches!(
        rust::emit(&graph),
        Err(g0_ir::BackendError::Validation(
            ValidationError::MissingConstantData { .. }
        ))
    ));
}

// verifies: REQ-JSON-005
// verifies: REQ-DYN-001
#[test]
fn json_upgrades_each_historical_layout_to_v4() {
    let (mlp, _) = mlp_graph();
    // v2 uses a quantization string, v3 an object. Both store plain data arrays.
    let mut constant = Graph::new("constant");
    let mut ty = TensorType::new(DType::Float32, vec![2]);
    ty.quantization = Some(Quantization::Legacy("per_channel_int8".into()));
    let x = constant.input("x", ty).unwrap();
    let w = constant
        .constant_f32("w", TensorType::new(DType::Float32, vec![2]), [0.5, -1.0])
        .unwrap();
    constant.set_output(x).unwrap();
    constant.set_output(w).unwrap();

    for (version, fixture, expected) in [
        (1, MLP_V1_JSON, &mlp),
        (2, CONSTANT_V2_JSON, &constant),
        (3, CONSTANT_V3_JSON, &constant),
    ] {
        assert!(fixture.starts_with(&format!(r#"{{"format_version":{version},"#)));
        let graph = json::from_json(fixture).unwrap();
        graph.validate().unwrap();
        assert_eq!(&graph, expected, "v{version}");
        let upgraded = json::to_json(&graph);
        assert!(upgraded.starts_with(r#"{"format_version":4,"opset_version":1,"#));
        if version >= 2 {
            assert!(
                upgraded.contains(r#""quantization":{"kind":"legacy","value":"per_channel_int8"}"#)
            );
            assert!(upgraded.contains(
                r#""data":{"kind":"inline","storage_dtype":"float32","values":[0.5,-1.0]}"#
            ));
        }
        assert_eq!(&json::from_json(&upgraded).unwrap(), expected);
    }
}

// clarifies: REQ-JSON-005
#[test]
fn json_reader_accepts_legacy_json_without_format_version() {
    let (graph, _) = mlp_graph();

    let parsed = json::from_json(MLP_LEGACY_JSON).unwrap();

    assert_eq!(parsed, graph);
    assert!(json::to_json(&parsed).starts_with("{\"format_version\":4,\"opset_version\":1,"));
}

// verifies: REQ-JSON-005
#[test]
fn json_reader_rejects_unsupported_format_version() {
    assert_eq!(
        json::from_json(UNSUPPORTED_VERSION_JSON),
        Err(JsonError::UnsupportedVersion(99))
    );
}

// clarifies: REQ-JSON-003
#[test]
fn json_reader_rejects_unknown_operation_and_dtype() {
    assert!(matches!(
        json::from_json(UNKNOWN_OPERATION_JSON),
        Err(JsonError::Schema(message)) if message.contains("unknown operation")
    ));
    assert!(matches!(
        json::from_json(UNKNOWN_DTYPE_JSON),
        Err(JsonError::Schema(message)) if message.contains("unknown dtype")
    ));
}

// clarifies: REQ-JSON-003
#[test]
fn json_reader_rejects_schema_shape_mismatches_and_missing_required_fields() {
    assert!(matches!(
        json::from_json(NON_CONTIGUOUS_VALUE_ID_JSON),
        Err(JsonError::Schema(message)) if message.contains("value id 1 does not match array index 0")
    ));
    assert!(matches!(
        json::from_json(NON_CONTIGUOUS_NODE_ID_JSON),
        Err(JsonError::Schema(message)) if message.contains("node id 1 does not match array index 0")
    ));
    assert!(matches!(
        json::from_json(MISSING_NAME_JSON),
        Err(JsonError::Schema(message)) if message.contains("root is missing `name`")
    ));
}

// clarifies: REQ-JSON-003
#[test]
fn json_reader_rejects_unknown_node_references() {
    assert!(matches!(
        json::from_json(UNKNOWN_PRODUCER_NODE_JSON),
        Err(JsonError::Schema(message)) if message.contains("value producer references unknown node n99")
    ));
}

// clarifies: REQ-JSON-003
#[test]
fn json_reader_rejects_unknown_value_references() {
    assert!(matches!(
        json::from_json(BAD_REFERENCE_JSON),
        Err(JsonError::Schema(message)) if message.contains("unknown value v99")
    ));
}

// clarifies: REQ-JSON-002
#[test]
fn json_reader_rejects_malformed_json_fixture() {
    assert!(matches!(
        json::from_json(MALFORMED_JSON),
        Err(JsonError::Parse { .. })
    ));
}

// verifies: REQ-JSON-002
#[test]
fn json_reader_rejects_duplicate_members() {
    for document in [
        r#"{"name":"a","name":"a"}"#,
        r#"{"outer":{"x":1,"\u0078":2}}"#,
        r#"{"unknown":0,"unknown":1}"#,
    ] {
        assert!(matches!(
            json::check_syntax(document),
            Err(JsonError::Parse { .. })
        ));
        assert!(json::from_json(document)
            .unwrap_err()
            .to_string()
            .contains("duplicate object member"));
    }
    assert!(json::check_syntax(r#"{"x":1,"nested":{"x":2}}"#).is_ok());
}

// verifies: REQ-JSON-011
#[test]
fn json_reader_decodes_unicode_surrogate_pairs() {
    let escaped = MLP_V1_JSON.replacen("\"name\":\"mlp\"", "\"name\":\"\\uD83D\\uDE00\"", 1);

    let graph = json::from_json(&escaped).unwrap();

    assert_eq!(graph.name, "😀");

    for invalid in ["\\uD83D", "\\uDE00", "\\uD83D\\u0041"] {
        let escaped =
            MLP_V1_JSON.replacen("\"name\":\"mlp\"", &format!("\"name\":\"{invalid}\""), 1);
        assert!(matches!(
            json::from_json(&escaped),
            Err(JsonError::Parse { .. })
        ));
    }
}

// verifies: REQ-JSON-001
#[test]
fn json_roundtrip_preserves_integral_float_attributes() {
    let (mut graph, _) = mlp_graph();
    graph.nodes[0]
        .attributes
        .insert("float".to_string(), g0_ir::AttributeValue::Float(1.0));
    graph.nodes[0].attributes.insert(
        "floats".to_string(),
        g0_ir::AttributeValue::Floats(vec![1.0, 2.5]),
    );

    let serialized = json::to_json(&graph);
    let parsed = json::from_json(&serialized).unwrap();

    assert!(serialized.contains("\"float\":1.0"));
    assert!(serialized.contains("\"floats\":[1.0,2.5]"));
    assert_eq!(parsed, graph);

    graph.nodes[0].attributes.insert(
        "empty".to_string(),
        g0_ir::AttributeValue::Floats(Vec::new()),
    );
    let parsed = json::from_json(&json::to_json(&graph)).unwrap();
    assert_eq!(
        parsed.nodes[0].attributes["empty"],
        g0_ir::AttributeValue::Ints(Vec::new())
    );
}

// verifies: REQ-QNT-001
#[test]
fn json_v4_roundtrips_structured_quantization() {
    let mut graph = Graph::new("quantized_contract");
    let input = graph
        .input(
            "input",
            TensorType::new(DType::Float16, vec![2, 3]).with_quantization_spec(
                LinearQuantization {
                    storage_dtype: QuantizedStorageDType::Int4,
                    scheme: QuantizationScheme::Symmetric,
                    granularity: QuantizationGranularity::PerChannel { axis: 1 },
                    scales: vec![0.25, 0.5, 1.0],
                    zero_points: None,
                },
            ),
        )
        .unwrap();
    graph.set_output(input).unwrap();

    graph.validate().unwrap();
    let serialized = json::to_json(&graph);
    assert!(serialized.contains("\"format_version\":4"));
    assert!(serialized.contains("\"storage_dtype\":\"int4\""));
    assert!(serialized.contains("\"kind\":\"per_channel\",\"axis\":1"));
    assert_eq!(json::from_json(&serialized).unwrap(), graph);
}

// verifies: REQ-QNT-001
#[test]
fn json_reader_upgrades_legacy_quantization_to_a_v3_legacy_value() {
    let legacy = MLP_V1_JSON.replacen(
        "\"quantization\":null",
        "\"quantization\":\"per_channel_int8\"",
        1,
    );
    let graph = json::from_json(&legacy).unwrap();

    assert_eq!(
        graph.values[0].tensor.quantization,
        Some(Quantization::Legacy("per_channel_int8".to_string()))
    );
    assert!(json::to_json(&graph)
        .contains("\"quantization\":{\"kind\":\"legacy\",\"value\":\"per_channel_int8\"}"));
}

// verifies: REQ-QNT-002
// verifies: REQ-QNT-003
// verifies: REQ-VAL-008
#[test]
fn validation_rejects_invalid_structured_quantization_parameters() {
    let mut graph = Graph::new("invalid_quantization");
    let input = graph
        .input(
            "input",
            TensorType::new(DType::Float32, vec![2, 3]).with_quantization_spec(
                LinearQuantization {
                    storage_dtype: QuantizedStorageDType::UInt8,
                    scheme: QuantizationScheme::Affine,
                    granularity: QuantizationGranularity::PerChannel { axis: 1 },
                    scales: vec![0.25],
                    zero_points: Some(vec![0]),
                },
            ),
        )
        .unwrap();
    graph.set_output(input).unwrap();

    assert!(matches!(
        graph.validate(),
        Err(ValidationError::InvalidQuantizationParameterCount {
            parameter: "scales",
            expected: 3,
            actual: 1,
            ..
        })
    ));

    graph.values[input.0].tensor.dtype = DType::Float64;
    assert_eq!(
        graph.validate(),
        Err(ValidationError::InvalidQuantizationDType {
            value: input,
            dtype: DType::Float64
        })
    );
    graph.values[input.0].tensor.dtype = DType::Float32;
    let mut spec = LinearQuantization {
        storage_dtype: QuantizedStorageDType::Int4,
        scheme: QuantizationScheme::Affine,
        granularity: QuantizationGranularity::PerTensor,
        scales: vec![1.0],
        zero_points: None,
    };
    let mut check = |spec: &LinearQuantization| {
        graph.values[0].tensor.quantization = Some(Quantization::Linear(spec.clone()));
        graph.validate()
    };
    assert!(matches!(
        check(&spec),
        Err(ValidationError::InvalidQuantizationZeroPoint { .. })
    ));
    for (dtype, min, max) in [
        (QuantizedStorageDType::Int4, -8, 7),
        (QuantizedStorageDType::UInt4, 0, 15),
        (QuantizedStorageDType::Int8, -128, 127),
        (QuantizedStorageDType::UInt8, 0, 255),
    ] {
        spec.storage_dtype = dtype;
        for zp in [min - 1, min, max, max + 1] {
            spec.zero_points = Some(vec![zp]);
            assert_eq!(check(&spec).is_ok(), (min..=max).contains(&zp));
        }
    }
    spec.zero_points = Some(vec![]);
    assert!(matches!(
        check(&spec),
        Err(ValidationError::InvalidQuantizationParameterCount {
            parameter: "zero_points",
            ..
        })
    ));
    spec.scheme = QuantizationScheme::Symmetric;
    spec.zero_points = Some(vec![0]);
    assert!(matches!(
        check(&spec),
        Err(ValidationError::InvalidQuantizationZeroPoint { .. })
    ));
    spec.zero_points = None;
    for scale in [0., -1., f32::INFINITY, f32::NAN] {
        spec.scales = vec![scale];
        assert!(matches!(
            check(&spec),
            Err(ValidationError::InvalidQuantizationScale { .. })
        ));
    }
    spec.scales = vec![1.];
    spec.granularity = QuantizationGranularity::PerChannel { axis: 2 };
    assert!(matches!(
        check(&spec),
        Err(ValidationError::InvalidQuantizationAxis { .. })
    ));
    spec.granularity = QuantizationGranularity::PerBlock {
        axis: 1,
        block_size: 0,
    };
    assert!(matches!(
        check(&spec),
        Err(ValidationError::InvalidQuantizationBlockSize { .. })
    ));
}

// clarifies: REQ-OPS-004
#[test]
fn validation_rejects_invalid_matmul_output_shape() {
    let mut graph = Graph::new("bad_matmul");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let w = graph
        .constant("w", TensorType::new(DType::Float32, vec![3, 4]))
        .unwrap();

    graph
        .operation(
            "wrong",
            Operation::MatMul,
            [x, w],
            TensorType::new(DType::Float32, vec![2, 5]),
            BTreeMap::new(),
        )
        .unwrap();

    assert_eq!(
        graph.validate(),
        Err(ValidationError::ShapeMismatch {
            node: g0_ir::NodeId(2),
            expected: vec![2, 4],
            actual: vec![2, 5],
        })
    );

    let error = graph.validate().unwrap_err();
    let diagnostic = format_validation_error(&graph, &error);
    assert!(diagnostic.contains("`wrong`"));
    assert!(diagnostic.contains("MatMul"));
    assert!(diagnostic.contains("outputs=[v2 `wrong`]"));
}

// clarifies: REQ-OPS-009
#[test]
fn validation_rejects_invalid_reshape_element_count() {
    let mut graph = Graph::new("bad_reshape");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();

    graph
        .operation(
            "wrong",
            Operation::Reshape,
            [x],
            TensorType::new(DType::Float32, vec![5]),
            BTreeMap::from([("shape".to_string(), g0_ir::AttributeValue::Ints(vec![5]))]),
        )
        .unwrap();

    assert_eq!(
        graph.validate(),
        Err(ValidationError::InvalidReshape {
            node: g0_ir::NodeId(1),
            from: vec![2, 3],
            to: vec![5],
        })
    );
}

// clarifies: REQ-OPS-008
#[test]
fn validation_rejects_softmax_axis_out_of_range() {
    let mut graph = Graph::new("bad_softmax_axis");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();

    graph
        .operation(
            "wrong",
            Operation::Softmax,
            [x],
            TensorType::new(DType::Float32, vec![2, 3]),
            BTreeMap::from([("axis".to_string(), g0_ir::AttributeValue::Int(2))]),
        )
        .unwrap();

    assert_eq!(
        graph.validate(),
        Err(ValidationError::InvalidSoftmaxAxis {
            node: g0_ir::NodeId(1),
            axis: 2,
            rank: 2,
        })
    );
}

// clarifies: REQ-OPS-008
#[test]
fn softmax_builder_preserves_an_explicit_axis() {
    let mut graph = Graph::new("softmax_axis");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let y = graph.softmax_with_axis("y", x, 0).unwrap();
    graph.set_output(y).unwrap();

    graph.validate().unwrap();
    assert_eq!(
        graph.nodes[1].attributes.get("axis"),
        Some(&g0_ir::AttributeValue::Int(0))
    );

    let generated = rust::emit(&graph).unwrap();
    assert!(generated.contains("g0_ir_kernels::softmax(&x, &[2, 3], 0)"));
}

// clarifies: REQ-OPS-009
#[test]
fn validation_rejects_reshape_missing_or_invalid_shape_attribute() {
    let mut missing = Graph::new("reshape_missing_shape_attr");
    let x_missing = missing
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();

    missing
        .operation(
            "wrong",
            Operation::Reshape,
            [x_missing],
            TensorType::new(DType::Float32, vec![6]),
            BTreeMap::new(),
        )
        .unwrap();

    assert_eq!(
        missing.validate(),
        Err(ValidationError::MissingAttribute {
            node: g0_ir::NodeId(1),
            name: "shape".to_string(),
        })
    );

    let mut invalid = Graph::new("reshape_invalid_shape_attr");
    let x_invalid = invalid
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();

    invalid
        .operation(
            "wrong",
            Operation::Reshape,
            [x_invalid],
            TensorType::new(DType::Float32, vec![6]),
            BTreeMap::from([("shape".to_string(), g0_ir::AttributeValue::Ints(vec![-6]))]),
        )
        .unwrap();

    assert_eq!(
        invalid.validate(),
        Err(ValidationError::InvalidAttribute {
            node: g0_ir::NodeId(1),
            name: "shape".to_string(),
        })
    );
}

// clarifies: REQ-VAL-007
#[test]
fn fixture_invalid_matmul_shape_reports_graph_context() {
    let graph = json::from_json(INVALID_MATMUL_SHAPE_JSON).unwrap();

    let error = graph.validate().unwrap_err();
    let diagnostic = format_validation_error(&graph, &error);

    assert!(diagnostic.contains("`wrong`"));
    assert!(diagnostic.contains("MatMul"));
    assert!(diagnostic.contains("outputs=[v2 `wrong`]"));
}

// clarifies: REQ-CLI-002
#[test]
fn cli_commands_check_dot_and_canonicalize_fixture_json() {
    let (graph, _) = mlp_graph();

    assert_eq!(json::from_json(MLP_V1_JSON).unwrap(), graph);
    assert_eq!(
        run_cli(["check", "graph.json"], MLP_V1_JSON).unwrap(),
        "ok\n"
    );

    let dot = run_cli(["dot", "graph.json"], MLP_V1_JSON).unwrap();
    assert!(dot.contains("digraph mlp"));
    assert!(dot.contains("Softmax"));

    let rust_error = run_cli(["rust", "graph.json"], MLP_V1_JSON).unwrap_err();
    assert!(rust_error.contains("constant value v1 has no inline data"));

    let rust_code = run_cli(["rust", "graph.json"], EXECUTION_MLP_JSON).unwrap();
    assert!(rust_code.contains("pub fn run_execution_mlp("));

    assert_eq!(
        run_cli(["json", "graph.json"], MLP_LEGACY_JSON).unwrap(),
        json::to_json(&graph)
    );

    let optimized = run_cli(["optimize", "graph.json"], EXECUTION_MLP_JSON).unwrap();
    let optimized_graph = json::from_json(&optimized).unwrap();
    optimized_graph.validate().unwrap();
}

// clarifies: REQ-CLI-001
#[test]
fn cli_help_is_stable() {
    let help = run_cli_no_input(["--help"]).unwrap();

    assert_eq!(
        help,
        "\
usage: g0-ir <command> <path.json> [options] [-- <args>...]
       g0-ir weights <path.girw>
       g0-ir capabilities <backend>
       g0-ir import <frontend> [<args>...]

commands:
  check         validate a G0-IR JSON file
  dot           validate and emit Graphviz DOT
  json          canonicalize G0-IR JSON
  optimize      validate and optimize G0-IR JSON
  run           execute a G0-IR JSON file on the reference executor
  rust          validate and emit Rust code
  vex           validate and write a VeX document with --out <file.vex>
  weights       inspect and verify a .girw weight package
  capabilities  print a backend's capability profile
  import        run g0-ir-import-<frontend> and canonicalize its JSON
  <other>       run the external backend g0-ir-<other> from PATH
  help          show this help

options:
  --weights <dir>          resolve external .girw weights from <dir>
  --input <name>=<v1,...>  override graph input values for `g0-ir run`
  --dim <name>=<size>      bind a symbolic dimension of a graph template
  --shape <name>=<d1,...>  bind a runtime input shape for run/check/json
  --out <path>             VeX output file or backend output directory
  --no-optimize            skip G0-IR's optimization passes
  -- <args>...             pass the remaining arguments to the backend
"
    );
    assert_eq!(run_cli_no_input(["help"]).unwrap(), help);
    assert_eq!(run_cli_no_input(["bogus"]).unwrap_err(), help);
    let unknown = run_cli_no_input(["bogus", "missing.json"]).unwrap_err();
    assert!(unknown.starts_with("unknown command `bogus`: no built-in command and no `g0-ir-bogus"));
    assert!(unknown.ends_with(&help));
}

// clarifies: REQ-CLI-003
#[test]
fn cli_check_reports_graph_context_for_validation_errors() {
    let error = run_cli(["check", "graph.json"], INVALID_MATMUL_SHAPE_JSON).unwrap_err();

    assert!(error.contains("check graph.json:"));
    assert!(error.contains("`wrong`"));
    assert!(error.contains("MatMul"));
    assert!(error.contains("outputs=[v2 `wrong`]"));
}

// verifies: REQ-CLI-003
#[test]
fn cli_reports_json_parse_and_schema_errors_with_command_and_path_context() {
    let parse_error = run_cli(["check", "graph.json"], "{").unwrap_err();
    assert!(parse_error.contains("check graph.json:"));
    assert!(parse_error.contains("JSON parse error"));

    let schema_error = run_cli(["json", "graph.json"], MISSING_NAME_JSON).unwrap_err();
    assert!(schema_error.contains("json graph.json:"));
    assert!(schema_error.contains("JSON schema error"));
    assert!(schema_error.contains("root is missing `name`"));
}

fn mlp_graph() -> (Graph, g0_ir::ValueId) {
    let mut graph = Graph::new("mlp");

    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![1, 784]))
        .unwrap();
    let w1 = graph
        .constant("W1", TensorType::new(DType::Float32, vec![784, 128]))
        .unwrap();
    let b1 = graph
        .constant("b1", TensorType::new(DType::Float32, vec![128]))
        .unwrap();

    let z1_linear = graph.matmul("z1_linear", x, w1).unwrap();
    let z1 = graph.add("z1", z1_linear, b1).unwrap();
    let a1 = graph.relu("a1", z1).unwrap();
    let y = graph.softmax("y", a1).unwrap();
    graph.set_output(y).unwrap();

    (graph, y)
}

// clarifies: REQ-CAP-008
#[test]
fn executable_rust_and_coreai_profiles_support_all_opset1_operations() {
    use g0_ir::emitters::rust::emit_rust;

    let mut graph = Graph::new("opset1_pipeline");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let s = graph.sigmoid("sig", x).unwrap();
    let t = graph.tanh("tanh_op", s).unwrap();
    let r = graph.reshape("reshaped", t, vec![3, 2]).unwrap();
    let tr = graph.transpose("trans", r, vec![1, 0]).unwrap();
    graph.set_output(tr).unwrap();

    assert!(graph.validate().is_ok());
    assert!(graph.validate_executable_f32().is_ok());

    let rust_code = emit_rust(&graph).unwrap();
    assert!(rust_code.contains("g0_ir_transpose"));
    assert!(rust_code.contains(".tanh()"));
    assert!(rust_code.contains("1.0 / (1.0 + (-value).exp())"));

    let directory = std::env::temp_dir().join(format!("g0-ir-opset1-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("opset1_pipeline.rs");
    let binary = directory.join("opset1_pipeline");
    fs::write(
        &source,
        format!(
            "{rust_code}\nfn main() {{\n    let out = run_opset1_pipeline(&[0.5, -1.0, 2.0, 0.0, 1.5, -0.5]);\n    println!(\"{{:?}}\", out);\n}}\n"
        ),
    )
    .unwrap();

    let compile = support::rustc()
        .args([
            source.as_os_str(),
            "-O".as_ref(),
            "-o".as_ref(),
            binary.as_os_str(),
        ])
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "generated Rust did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "generated Rust did not run: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let values = String::from_utf8(run.stdout)
        .unwrap()
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|value| value.trim().parse::<f32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(values.len(), 6);
    let sig = |v: f32| 1.0f32 / (1.0f32 + (-v).exp());
    let t0 = sig(0.5).tanh();
    let t1 = sig(-1.0).tanh();
    let t2 = sig(2.0).tanh();
    let t3 = sig(0.0).tanh();
    let t4 = sig(1.5).tanh();
    let t5 = sig(-0.5).tanh();
    let expected = [t0, t2, t4, t1, t3, t5];
    for (actual, exp) in values.iter().zip(expected.iter()) {
        assert!(
            (actual - exp).abs() < 1e-5,
            "actual {actual} != expected {exp}"
        );
    }

    fs::remove_dir_all(directory).unwrap();
}

// verifies: REQ-RUST-001
#[test]
fn executable_f32_graph_roundtrips_generates_and_runs_against_golden_values() {
    use g0_ir::emitters::rust::emit_rust;

    let mut graph = Graph::new("execution_mlp");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![1, 2]))
        .unwrap();
    let weights = graph
        .constant_f32(
            "weights",
            TensorType::new(DType::Float32, vec![2, 2]),
            vec![0.5, -0.25, 1.0, 0.5],
        )
        .unwrap();
    let bias = graph
        .constant_f32(
            "bias",
            TensorType::new(DType::Float32, vec![2]),
            vec![0.1, -0.2],
        )
        .unwrap();
    let linear = graph.matmul("linear", input, weights).unwrap();
    let biased = graph.add("biased", linear, bias).unwrap();
    let activated = graph.relu("activated", biased).unwrap();
    let output = graph.softmax("output", activated).unwrap();
    graph.set_output(output).unwrap();

    graph.validate_executable_f32().unwrap();
    let serialized = json::to_json(&graph);
    assert!(serialized.contains(
        "\"data\":{\"kind\":\"inline\",\"storage_dtype\":\"float32\",\"values\":[0.5,-0.25,1.0,0.5]}"
    ));
    assert_eq!(json::from_json(&serialized).unwrap(), graph);
    assert_eq!(json::from_json(EXECUTION_MLP_JSON).unwrap(), graph);

    let generated = emit_rust(&graph).unwrap();
    assert!(generated.contains("g0_ir_add_in_place(linear, &bias"));
    assert!(generated.contains("let mut activated = biased;"));
    assert!(generated.contains("g0_ir_softmax_last_axis_in_place(&mut output, 2);"));
    let directory = std::env::temp_dir().join(format!("g0-ir-execution-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("execution_mlp.rs");
    let binary = directory.join("execution_mlp");
    fs::write(
        &source,
        format!(
            "{generated}\nfn main() {{\n    println!(\"{{:?}}\", run_execution_mlp(&[1.0, 2.0]));\n}}\n"
        ),
    )
    .unwrap();

    let compile = support::rustc()
        .args([
            source.as_os_str(),
            "-O".as_ref(),
            "-o".as_ref(),
            binary.as_os_str(),
        ])
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "generated Rust did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "generated Rust did not run: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    let values = String::from_utf8(run.stdout)
        .unwrap()
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .map(|value| value.trim().parse::<f32>().unwrap())
        .collect::<Vec<_>>();
    assert_eq!(values.len(), 2);
    assert!((values[0] - 0.885_947_6).abs() < 1e-6);
    assert!((values[1] - 0.114_052_4).abs() < 1e-6);

    fs::remove_dir_all(directory).unwrap();
}

// clarifies: REQ-RUST-004
#[test]
fn executable_rust_reuses_temporary_values_for_general_broadcast_addition() {
    use g0_ir::emitters::rust::emit_rust;

    let mut graph = Graph::new("broadcast_add");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 4, 3]))
        .unwrap();
    let temporary = graph.relu("temporary", input).unwrap();
    let bias = graph
        .constant_f32(
            "bias",
            TensorType::new(DType::Float32, vec![1, 4, 1]),
            vec![0.5, -1.0, 2.0, -0.25],
        )
        .unwrap();
    let output = graph.add("output", temporary, bias).unwrap();
    graph.set_output(output).unwrap();

    let generated = emit_rust(&graph).unwrap();
    assert!(generated.contains("g0_ir_add_in_place(temporary, &bias, &[1, 4, 1], &[2, 4, 3])"));

    let directory = std::env::temp_dir().join(format!("g0-ir-broadcast-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("broadcast_add.rs");
    let binary = directory.join("broadcast_add");
    fs::write(
        &source,
        format!(
            "{generated}\nfn main() {{\n    let input = [-2.0, -1.0, 0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0, 10.0, 11.0, 12.0, 13.0, 14.0, 15.0, 16.0, 17.0, 18.0, 19.0, 20.0, 21.0];\n    let output = run_broadcast_add(&input);\n    let bias = [0.5, -1.0, 2.0, -0.25];\n    for (index, actual) in output.iter().enumerate() {{\n        let expected = input[index].max(0.0) + bias[(index / 3) % 4];\n        assert_eq!(*actual, expected, \"unexpected value at {{index}}\");\n    }}\n}}\n"
        ),
    )
    .unwrap();

    let compile = support::rustc()
        .args([
            source.as_os_str(),
            "-O".as_ref(),
            "-o".as_ref(),
            binary.as_os_str(),
        ])
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "generated Rust did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );

    let run = Command::new(&binary).output().unwrap();
    assert!(
        run.status.success(),
        "generated Rust did not run: {}",
        String::from_utf8_lossy(&run.stderr)
    );
    fs::remove_dir_all(directory).unwrap();
}

// clarifies: REQ-WGT-006
#[test]
fn external_weight_package_roundtrips_and_resolves() {
    let directory = std::env::temp_dir().join(format!("g0-ir-weights-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let package = directory.join("weights.girw");
    let bytes = [0.5f32, -0.25, 1.0, 0.5]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();

    let mut builder = WeightPackageBuilder::new();
    builder
        .add("weights", WeightStorageDType::Float32, 4, bytes.clone())
        .unwrap();
    let reference = builder.write_to(&package).unwrap().pop().unwrap();

    let mut graph = Graph::new("external_weights");
    let weights = graph
        .constant_external(
            "weights",
            TensorType::new(DType::Float32, vec![2, 2]),
            reference.clone(),
        )
        .unwrap();
    graph.set_output(weights).unwrap();

    graph.validate().unwrap();
    let resolver = FileWeightResolver::new(&directory);
    graph.validate_with_resolver(&resolver).unwrap();

    let serialized = json::to_json(&graph);
    assert!(serialized.contains("\"kind\":\"external\""));
    assert!(serialized.contains("\"storage_dtype\":\"float32\""));
    let parsed = json::from_json(&serialized).unwrap();
    assert_eq!(parsed, graph);
    parsed.validate_with_resolver(&resolver).unwrap();

    let resolved = resolver.resolve(&reference).unwrap();
    assert_eq!(resolved, bytes);
    fs::remove_dir_all(directory).unwrap();
}

// verifies: REQ-WGT-007
#[test]
fn external_weights_require_matching_shape_size_and_storage_dtype() {
    let mut graph = Graph::new("invalid_external_weights");
    let value = graph
        .constant_external(
            "weights",
            TensorType::new(DType::Float32, vec![2]),
            g0_ir::ExternalTensorData {
                package: "weights.girw".to_string(),
                offset: 24,
                byte_length: 2,
                element_count: 2,
                storage_dtype: WeightStorageDType::Float16,
            },
        )
        .unwrap();
    graph.set_output(value).unwrap();

    assert!(matches!(
        graph.validate(),
        Err(ValidationError::InvalidExternalDataLength {
            value: ValueId(0),
            expected: 4,
            actual: 2,
        })
    ));

    if let Some(TensorData::External(reference)) = graph.values[0].data.as_mut() {
        reference.byte_length = 4;
        reference.storage_dtype = WeightStorageDType::Float16;
    }
    assert!(matches!(
        graph.validate(),
        Err(ValidationError::InvalidExternalStorageDType {
            value: ValueId(0),
            storage_dtype: WeightStorageDType::Float16,
        })
    ));
}

// clarifies: REQ-VAL-004
#[test]
fn version_2_requires_data_fields_and_validates_constant_payload_lengths() {
    let mut graph = Graph::new("constant_data");
    let error = graph
        .constant_f32(
            "weights",
            TensorType::new(DType::Float32, vec![2]),
            vec![1.0],
        )
        .unwrap_err();
    assert!(matches!(
        error,
        g0_ir::GraphError::InvalidConstantData {
            expected: 2,
            actual: 1
        }
    ));

    let missing_data = CONSTANT_V2_JSON.replacen(r#","data":[0.5,-1.0]"#, "", 1);
    assert!(matches!(
        json::from_json(&missing_data),
        Err(JsonError::Schema(message)) if message.contains("value is missing `data`")
    ));
}

// clarifies: REQ-OPS-010
#[test]
fn validation_rejects_invalid_transpose_perm() {
    let mut graph = Graph::new("bad_transpose");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();

    graph
        .operation(
            "tr",
            Operation::Transpose,
            [x],
            TensorType::new(DType::Float32, vec![3, 2]),
            BTreeMap::from([("perm".to_string(), g0_ir::AttributeValue::Ints(vec![0, 0]))]),
        )
        .unwrap();

    assert_eq!(
        graph.validate(),
        Err(ValidationError::InvalidAttribute {
            node: g0_ir::NodeId(1),
            name: "perm".to_string(),
        })
    );
}

// clarifies: REQ-JSON-010
#[test]
fn opset2_builders_validate_and_roundtrip_static_contracts() {
    let mut graph = Graph::new("opset2_contracts");
    let left = graph
        .input("left", TensorType::new(DType::Float32, vec![2, 3, 4]))
        .unwrap();
    let right = graph
        .input("right", TensorType::new(DType::Float32, vec![1, 4, 5]))
        .unwrap();
    let condition = graph
        .input("condition", TensorType::new(DType::Bool, vec![2, 3, 4]))
        .unwrap();
    let indices = graph
        .input("indices", TensorType::new(DType::Int64, vec![2]))
        .unwrap();

    let product = graph.matmul("product", left, right).unwrap();
    assert_eq!(graph.tensor(product).unwrap().shape, vec![2, 3, 5]);
    let scaled = graph.mul("scaled", product, right).unwrap_err();
    assert!(matches!(scaled, g0_ir::GraphError::InvalidBroadcast { .. }));
    let reduced = graph
        .reduce_mean("reduced", product, vec![-1], true)
        .unwrap();
    assert_eq!(graph.tensor(reduced).unwrap().shape, vec![2, 3, 1]);
    let selected = graph
        .where_select("selected", condition, left, left)
        .unwrap();
    assert_eq!(graph.tensor(selected).unwrap().shape, vec![2, 3, 4]);
    let gathered = graph.gather("gathered", left, indices, 1).unwrap();
    assert_eq!(graph.tensor(gathered).unwrap().shape, vec![2, 2, 4]);
    let sliced = graph
        .slice("sliced", left, vec![0], vec![2], None, None)
        .unwrap();
    assert_eq!(graph.tensor(sliced).unwrap().shape, vec![2, 3, 4]);
    let expanded = graph.expand("expanded", reduced, vec![2, 3, 5]).unwrap();
    assert_eq!(graph.tensor(expanded).unwrap().shape, vec![2, 3, 5]);
    let unsqueezed = graph.unsqueeze("unsqueezed", gathered, vec![1]).unwrap();
    let squeezed = graph.squeeze("squeezed", unsqueezed, vec![1]).unwrap();
    assert_eq!(graph.tensor(squeezed).unwrap().shape, vec![2, 2, 4]);
    let padded = graph
        .pad("padded", left, vec![0, 1, 0, 0, 0, 0], 0.0)
        .unwrap();
    assert_eq!(graph.tensor(padded).unwrap().shape, vec![2, 4, 4]);
    let concatenated = graph.concat("concatenated", vec![left, left], 0).unwrap();
    assert_eq!(graph.tensor(concatenated).unwrap().shape, vec![4, 3, 4]);

    graph.set_output(product).unwrap();
    assert_eq!(graph.opset_version, 2);
    graph.validate().unwrap();
    let serialized = json::to_json(&graph);
    assert!(serialized.starts_with("{\"format_version\":4,\"opset_version\":2,"));
    assert_eq!(json::from_json(&serialized).unwrap(), graph);
}

// clarifies: REQ-OPS-034
#[test]
fn opset2_cnn_and_norm_builders_validate_static_shapes() {
    let mut graph = Graph::new("opset2_cnn_norm");
    let image = graph
        .input("image", TensorType::new(DType::Float32, vec![2, 3, 8, 8]))
        .unwrap();
    let kernel = graph
        .input("kernel", TensorType::new(DType::Float32, vec![4, 3, 3, 3]))
        .unwrap();
    let conv = graph
        .conv2d("conv", image, kernel, None, [1, 1], [0, 0, 0, 0], [1, 1], 1)
        .unwrap();
    assert_eq!(graph.tensor(conv).unwrap().shape, vec![2, 4, 6, 6]);
    let pool = graph
        .max_pool2d("pool", conv, [2, 2], [2, 2], [0, 0, 0, 0])
        .unwrap();
    assert_eq!(graph.tensor(pool).unwrap().shape, vec![2, 4, 3, 3]);

    let norm_input = graph
        .input("norm_input", TensorType::new(DType::Float32, vec![2, 3, 8]))
        .unwrap();
    let normalized = graph
        .layer_norm("layer_norm", norm_input, vec![8], 1e-5, None, None)
        .unwrap();
    let rms = graph
        .rms_norm("rms_norm", normalized, vec![8], 1e-5, None)
        .unwrap();
    graph.set_output(rms).unwrap();

    graph.validate().unwrap();
    assert_eq!(graph.opset_version, 2);
}

// clarifies: REQ-OPS-004
#[test]
fn opset2_builders_reject_empty_reduction_axes_and_mismatched_matmul_dtypes() {
    let mut graph = Graph::new("opset2_invalid_builder_inputs");
    let float = graph
        .input("float", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let integer = graph
        .input("integer", TensorType::new(DType::Int64, vec![3, 4]))
        .unwrap();

    assert!(matches!(
        graph.matmul("mismatched", float, integer),
        Err(g0_ir::GraphError::InvalidOperationShape {
            operation: Operation::MatMul,
            ..
        })
    ));
    assert!(matches!(
        graph.reduce_sum("empty_reduction", float, Vec::<i64>::new(), true),
        Err(g0_ir::GraphError::InvalidAttribute {
            operation: Operation::ReduceSum,
            name
        }) if name == "axes"
    ));
}

// clarifies: REQ-JSON-003
#[test]
fn opset1_json_rejects_opset2_operation() {
    let mut graph = Graph::new("opset2_json");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let output = graph.neg("output", input).unwrap();
    graph.set_output(output).unwrap();

    let opset2_json = json::to_json(&graph);
    let opset1_json = opset2_json.replacen("\"opset_version\":2", "\"opset_version\":1", 1);
    assert!(matches!(
        json::from_json(&opset1_json),
        Err(JsonError::UnsupportedOperationForOpset {
            operation,
            opset_version: 1
        }) if operation == "Neg"
    ));

    let mut batched = Graph::new("batched_matmul_json");
    let left = batched
        .input("left", TensorType::new(DType::Float32, vec![2, 3, 4]))
        .unwrap();
    let right = batched
        .input("right", TensorType::new(DType::Float32, vec![1, 4, 5]))
        .unwrap();
    let output = batched.matmul("output", left, right).unwrap();
    batched.set_output(output).unwrap();
    let opset1_json =
        json::to_json(&batched).replacen("\"opset_version\":2", "\"opset_version\":1", 1);

    assert!(matches!(
        json::from_json(&opset1_json),
        Err(JsonError::UnsupportedOperationForOpset {
            operation,
            opset_version: 1
        }) if operation == "MatMul"
    ));
}

// clarifies: REQ-JSON-001
#[test]
fn typed_inline_constants_round_trip_through_json() {
    let mut graph = Graph::new("typed_constants");
    let ids = graph
        .constant_i64(
            "ids",
            TensorType::new(DType::Int64, vec![3]),
            vec![-2, 0, 9_000_000_000],
        )
        .unwrap();
    let small = graph
        .constant_i64("small", TensorType::new(DType::Int32, vec![1]), vec![7])
        .unwrap();
    let mask = graph
        .constant_bool(
            "mask",
            TensorType::new(DType::Bool, vec![2]),
            vec![true, false],
        )
        .unwrap();
    let _ = (small, mask);
    graph.set_output(ids).unwrap();
    graph.validate().unwrap();

    let serialized = json::to_json(&graph);
    assert!(serialized.contains(
        "{\"kind\":\"inline\",\"storage_dtype\":\"int64\",\"values\":[-2,0,9000000000]}"
    ));
    assert!(serialized
        .contains("{\"kind\":\"inline\",\"storage_dtype\":\"bool\",\"values\":[true,false]}"));
    let restored = json::from_json(&serialized).unwrap();
    restored.validate().unwrap();
    assert_eq!(json::to_json(&restored), serialized);

    let mut overflow = Graph::new("int32_overflow");
    let value = overflow
        .constant_i64(
            "value",
            TensorType::new(DType::Int32, vec![1]),
            vec![i64::from(i32::MAX) + 1],
        )
        .unwrap();
    overflow.set_output(value).unwrap();
    assert!(matches!(
        overflow.validate(),
        Err(ValidationError::InvalidConstantDataType { .. })
    ));

    let mut mismatched = Graph::new("bool_as_float");
    let value = mismatched
        .constant_bool(
            "value",
            TensorType::new(DType::Float32, vec![1]),
            vec![true],
        )
        .unwrap();
    mismatched.set_output(value).unwrap();
    assert!(matches!(
        mismatched.validate(),
        Err(ValidationError::InvalidConstantDataType { .. })
    ));
}

// verifies: REQ-JSON-010
#[test]
fn json_format_and_opset_versions_are_independent() {
    let v1 = MLP_V1_JSON.replace(
        r#""format_version":1"#,
        r#""format_version":1,"opset_version":1"#,
    );
    let v4 = json::to_json(&json::from_json(CONSTANT_V3_JSON).unwrap());
    for doc in [v1.as_str(), CONSTANT_V2_JSON, CONSTANT_V3_JSON, &v4] {
        let mut expected = json::from_json(doc).unwrap();
        for opset in 1..=5 {
            let input = doc.replace(
                r#""opset_version":1"#,
                &format!(r#""opset_version":{opset}"#),
            );
            let graph = json::from_json(&input).unwrap();
            expected.opset_version = opset;
            assert_eq!(graph, expected);
            graph.validate().unwrap();
            let canonical = json::to_json(&graph);
            assert!(canonical.starts_with(r#"{"format_version":4,"#));
            assert_eq!(json::from_json(&canonical).unwrap(), graph);
        }
        let future = doc.replace(r#""opset_version":1"#, r#""opset_version":6"#);
        assert!(matches!(
            json::from_json(&future),
            Err(JsonError::UnsupportedOpsetVersion(6))
        ));
    }
    for bad in [
        CONSTANT_V2_JSON.replace(r#""format_version":2"#, r#""format_version":3"#),
        CONSTANT_V3_JSON.replace(r#""format_version":3"#, r#""format_version":2"#),
        CONSTANT_V3_JSON.replace(r#""format_version":3"#, r#""format_version":4"#),
        v4.replace(r#""format_version":4"#, r#""format_version":3"#),
        v4.replace(r#""kind":"inline""#, r#""kind":"unknown""#),
        v4.replace(r#""kind":"legacy""#, r#""kind":"unknown""#),
    ] {
        assert!(
            matches!(json::from_json(&bad), Err(JsonError::Schema(_))),
            "{bad}"
        );
    }
}

// verifies: REQ-JSON-011
#[test]
fn canonical_names_escapes_and_metadata() {
    let (mut graph, _) = mlp_graph();
    graph.name = "😀\"\\\n\r\t\u{1f}".into();
    graph.nodes[0].name = None;
    graph.values[0].name = Some("ä".into());
    graph.values[0].tensor.name = Some("e\u{301}".into());
    for metadata in [&mut graph.metadata, &mut graph.nodes[0].metadata] {
        metadata.insert("😀".into(), "last".into());
        metadata.insert("Ａ".into(), "second".into());
        metadata.insert("a".into(), "first".into());
    }
    let text = json::to_json(&graph);
    assert!(text.contains(r#""name":"😀\"\\\n\r\t\u001f""#));
    assert_eq!(
        text.matches(r#""metadata":{"a":"first","Ａ":"second","😀":"last"}"#)
            .count(),
        2
    );
    let parsed = json::from_json(&text).unwrap();
    parsed.validate().unwrap();
    assert_eq!(parsed, graph);
    assert_eq!(json::to_json(&parsed), text);
}

// verifies: REQ-JSON-012
#[test]
fn canonical_numeric_forms_and_range_checks() {
    let text = json::to_json(&json::from_json(CONSTANT_V3_JSON).unwrap());
    let with_attrs = |attrs: &str| {
        text.replacen(
            r#""attributes":{}"#,
            &format!(r#""attributes":{{{attrs}}}"#),
            1,
        )
    };
    let doc = with_attrs(r#""z":[1,2e0],"i":1,"a":1E+0,"b":[1,2]"#);
    let canonical = json::to_json(&json::from_json(&doc).unwrap());
    assert!(canonical.contains(r#""attributes":{"a":1.0,"b":[1,2],"i":1,"z":[1.0,2.0]}"#));
    assert_eq!(
        json::to_json(&json::from_json(&canonical).unwrap()),
        canonical
    );
    for invalid in [
        with_attrs(r#""a":1e309"#),
        with_attrs(r#""i":9223372036854775808"#),
        text.replace("0.5", "1e39"),
        CONSTANT_V2_JSON.replace("0.5", "1e39"),
    ] {
        assert!(matches!(
            json::from_json(&invalid),
            Err(JsonError::Schema(_))
        ));
    }
}

// verifies: REQ-VAL-007
#[test]
fn shape_errors_preserve_operands_and_graph_context() {
    use g0_ir::{ExecutorError, GraphError, ReferenceExecutor};

    let mut g = Graph::new("shapes");
    let x = g
        .input("x", TensorType::new(DType::Float32, [2, 3]))
        .unwrap();
    let w = g
        .input("w", TensorType::new(DType::Float32, [2, 4]))
        .unwrap();
    let before = g.clone();
    assert!(matches!(g.matmul("mm", x, w),
        Err(GraphError::InvalidMatMulShape { left, right }) if left == [2, 3] && right == [2, 4]));
    assert!(matches!(g.reshape("flat", x, [5]),
        Err(GraphError::InvalidReshape { from, to }) if from == [2, 3] && to == [5]));
    assert!(matches!(g.transpose("swap", x, [1, 1]),
        Err(GraphError::InvalidTransposePermutation { rank: 2, perm }) if perm == [1, 1]));
    assert_eq!(g, before);

    let y = g.add("sum", x, x).unwrap();
    g.set_output(y).unwrap();
    g.nodes.last_mut().unwrap().inputs[1] = w;
    let error = g.validate().unwrap_err();
    assert!(matches!(error, ValidationError::InvalidBroadcast { .. }));
    let message = format_validation_error(&g, &error);
    for part in ["`sum`", "Add", "[2, 3]", "[2, 4]"] {
        assert!(message.contains(part), "{message}");
    }
    assert!(matches!(ReferenceExecutor::new(g), Err(ExecutorError::Validation(e)) if e == error));
}

// verifies: REQ-VAL-008
#[test]
fn executable_checks_follow_structural_validation() {
    let mut g = Graph::new("profile");
    let x = g.input("x", TensorType::new(DType::Float16, [1])).unwrap();
    let y = g
        .constant_f32("y", TensorType::new(DType::Float32, [1]), [1.])
        .unwrap();
    let err = g.validate_executable_f32().unwrap_err();
    assert_eq!(err, ValidationError::ExecutableRequiresSingleOutput);
    assert!(err.to_string().contains("at least one"));
    g.set_output(x).unwrap();
    g.set_output(y).unwrap();
    g.validate().unwrap();
    assert_eq!(
        g.validate_executable_f32(),
        Err(ValidationError::UnsupportedExecutableDType { value: x })
    );
    g.values[x.0].tensor.dtype = DType::Float32;
    g.validate_executable_f32().unwrap();

    let quantized = Some(Quantization::Legacy("int8".into()));
    g.values[x.0].tensor.quantization = quantized.clone();
    assert_eq!(
        g.validate_executable_f32(),
        Err(ValidationError::UnsupportedExecutableQuantization { value: x })
    );
    g.values[y.0].tensor.quantization = quantized;
    assert_eq!(
        g.validate_executable_f32(),
        Err(ValidationError::QuantizedConstantDataUnsupported { value: y })
    );
}

// verifies: REQ-TYP-003
#[test]
fn overflowing_tensor_shapes_fail_without_wrapping() {
    let edge = 1usize << (usize::BITS / 2);
    for shape in [vec![edge, edge], vec![0, edge, edge]] {
        let mut graph = Graph::new("overflow");
        assert!(graph
            .constant_f32("bad", TensorType::new(DType::Float32, shape.clone()), [])
            .is_err());
        assert!(graph.nodes.is_empty());
        let x = graph
            .input("x", TensorType::new(DType::Float32, [0]))
            .unwrap();
        assert!(graph.reshape("bad", x, shape.clone()).is_err());
        graph.values[x.0].tensor.shape = shape;
        graph.set_output(x).unwrap();
        assert!(matches!(
            graph.validate(),
            Err(ValidationError::TensorSizeOverflow { .. })
        ));
        assert!(g0_ir::ReferenceExecutor::new(graph).is_err());
    }
    let mut graph = Graph::new("byte_overflow");
    let x = graph
        .input(
            "x",
            TensorType::new(DType::Float64, [isize::MAX as usize / 8 + 1]),
        )
        .unwrap();
    graph.set_output(x).unwrap();
    assert!(matches!(
        graph.validate(),
        Err(ValidationError::TensorSizeOverflow { .. })
    ));
}
