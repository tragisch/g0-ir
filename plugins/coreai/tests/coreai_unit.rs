use g0_ir::optimizer::{optimize_with_options, OptimizationOptions};
use g0_ir::serialization::json;
use g0_ir::{
    Backend, BackendOutput, Capabilities, DType, EmitOptions, FileWeightResolver, Graph,
    LinearQuantization, Operation, Quantization, QuantizationGranularity, QuantizationScheme,
    QuantizedStorageDType, TensorType, ValidationError, WeightPackageBuilder, WeightStorageDType,
};
use g0_ir_coreai as coreai;
use std::io::Write;
use std::process::{Command, Stdio};

const EXECUTION_MLP_JSON: &str =
    include_str!("../../../crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json");

// clarifies: REQ-COREAI-001
#[test]
fn coreai_rejects_unsupported_input_types_and_state() {
    for dtype in [DType::Float64, DType::Int8, DType::UInt8] {
        let mut graph = Graph::new("unsupported");
        let input = graph.input("x", TensorType::new(dtype, [1])).unwrap();
        graph.set_output(input).unwrap();
        for result in [coreai::emit(&graph), coreai::emit_unoptimized(&graph)] {
            assert!(matches!(
                result,
                Err(g0_ir::BackendError::UnsupportedDType { .. })
            ));
        }
    }
    let mut graph = Graph::new("stateful");
    let input = graph
        .input("x", TensorType::new(DType::Float32, [1]))
        .unwrap();
    graph.set_output(input).unwrap();
    graph.state.push(g0_ir::StatePair::new(0, 0));
    assert!(coreai::emit(&graph)
        .unwrap_err()
        .to_string()
        .contains("stateful"));
    assert!(coreai::emit_unoptimized(&graph).is_err());
}

// clarifies: REQ-COREAI-002
#[test]
fn coreai_emits_safe_identifiers_and_python_strings() {
    let mut graph = Graph::new("names");
    let mut inputs = Vec::new();
    for name in [
        "np",
        "coreai",
        "v4",
        "duplicate",
        "duplicate",
        "quote\"\\\u{1}é",
    ] {
        inputs.push(
            graph
                .input(name, TensorType::new(DType::Float32, [1]))
                .unwrap(),
        );
    }
    let output = graph.add("sum", inputs[0], inputs[1]).unwrap();
    graph.set_output(output).unwrap();
    let code = coreai::emit_unoptimized(&graph).unwrap();
    for input in inputs {
        assert!(code.contains(&format!("_g0_ir_input_{}: Annotated", input.0)));
    }
    assert!(code.contains("\\u0001"));
    let mut python = Command::new("python3")
        .args(["-c", "import ast,sys; ast.parse(sys.stdin.read())"])
        .stdin(Stdio::piped())
        .spawn()
        .unwrap();
    python
        .stdin
        .take()
        .unwrap()
        .write_all(code.as_bytes())
        .unwrap();
    assert!(python.wait().unwrap().success());
}

// clarifies: REQ-COREAI-001
// clarifies: REQ-COREAI-002
#[test]
fn coreai_preserves_large_integer_range_and_rejects_int64_gather() {
    let mut graph = Graph::new("range");
    let output = graph.range("range", 0.0, 2.0, 1.0, DType::Int64).unwrap();
    graph.set_output(output).unwrap();
    let node = graph.values[output.0].producer.unwrap();
    graph.nodes[node.0].attributes.insert(
        "start".into(),
        g0_ir::AttributeValue::Int(9_007_199_254_740_993),
    );
    graph.nodes[node.0].attributes.insert(
        "limit".into(),
        g0_ir::AttributeValue::Int(9_007_199_254_740_995),
    );
    for code in [
        coreai::emit(&graph).unwrap(),
        coreai::emit_unoptimized(&graph).unwrap(),
    ] {
        assert!(
            code.contains("[9007199254740993, 9007199254740994]"),
            "{code}"
        );
    }
    let mut graph = Graph::new("gather");
    let data = graph
        .input("data", TensorType::new(DType::Float32, [3]))
        .unwrap();
    let indices = graph
        .input("indices", TensorType::new(DType::Int64, [1]))
        .unwrap();
    let output = graph.gather("output", data, indices, 0).unwrap();
    graph.set_output(output).unwrap();
    for result in [coreai::emit(&graph), coreai::emit_unoptimized(&graph)] {
        assert!(matches!(
            result,
            Err(g0_ir::BackendError::ProfileViolation { .. })
        ));
    }
}

// verifies: REQ-COREAI-001
#[test]
fn coreai_capabilities_roundtrip_and_match_free_functions() {
    let backend = coreai::CoreAiBackend;
    let caps = backend.capabilities();
    for version in 1..=3 {
        assert!(caps.supports_opset_version(version));
    }
    assert_eq!(
        Capabilities::from_profile_json(&caps.to_profile_json()).unwrap(),
        caps
    );

    let graph = json::from_json(EXECUTION_MLP_JSON).unwrap();
    let emitted = backend.emit(&graph, &EmitOptions::new()).unwrap();
    assert_eq!(emitted, BackendOutput::Text(coreai::emit(&graph).unwrap()));
    let mut multiple = graph;
    multiple.outputs.push(multiple.inputs[0]);
    assert!(matches!(
        coreai::validate(&multiple),
        Err(g0_ir::BackendError::RequiresSingleOutput { .. })
    ));
}

// verifies: REQ-COREAI-002
#[test]
fn coreai_backend_emits_complete_authoring_code_for_execution_mlp() {
    let graph = json::from_json(EXECUTION_MLP_JSON).unwrap();
    let generated = coreai::emit(&graph).unwrap();

    assert!(generated.contains("from coreai.authoring import AIProgram, Module, TensorSpec"));
    assert!(generated.contains("coreai.batch_matmul(input, v1)"));
    assert!(generated.contains("coreai.broadcasting_add(v3, v2)"));
    assert!(generated.contains("coreai.softmax(v5, np.array(-1, dtype=np.int32))"));
    assert!(generated.contains("np.array([0.5, -0.25, 1.0, 0.5], dtype=np.float32)"));
    assert!(!generated.contains("placeholder"));
}

// clarifies: REQ-COREAI-001
#[test]
fn coreai_backend_rejects_quantized_graphs_until_packed_weights_exist() {
    let mut graph = json::from_json(EXECUTION_MLP_JSON).unwrap();
    graph.values[1].tensor.quantization = Some(Quantization::Linear(LinearQuantization {
        storage_dtype: QuantizedStorageDType::Int8,
        scheme: QuantizationScheme::Symmetric,
        granularity: QuantizationGranularity::PerTensor,
        scales: vec![0.5],
        zero_points: None,
    }));

    assert!(matches!(
        coreai::emit(&graph),
        Err(g0_ir::BackendError::Validation(
            ValidationError::QuantizedConstantDataUnsupported { .. }
        ))
    ));
}

// verifies: REQ-COREAI-002
#[test]
fn coreai_supports_opset1_and_softmax_axis() {
    let mut graph = Graph::new("opset1_pipeline");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let s = graph.sigmoid("sig", x).unwrap();
    let t = graph.tanh("tanh_op", s).unwrap();
    let r = graph.reshape("reshaped", t, vec![3, 2]).unwrap();
    let tr = graph.transpose("trans", r, vec![1, 0]).unwrap();
    let sm = graph.softmax_with_axis("sm", tr, 0).unwrap();
    graph.set_output(sm).unwrap();

    let coreai_code = coreai::emit(&graph).unwrap();
    assert!(coreai_code.contains("coreai.sigmoid("));
    assert!(coreai_code.contains("coreai.tanh("));
    assert!(coreai_code.contains("coreai.reshape("));
    assert!(coreai_code.contains("coreai.transpose("));
    assert!(coreai_code.contains("np.array(0, dtype=np.int32)"));
}

// verifies: REQ-CAP-009
// verifies: REQ-COREAI-001
#[test]
fn coreai_rejects_operations_outside_its_profile() {
    for (dtype, spelling) in [
        (DType::Float16, "np.float16"),
        (DType::BFloat16, "ml_dtypes.bfloat16"),
    ] {
        let mut graph = Graph::new("half");
        let x = graph.input("x", TensorType::new(dtype, [2])).unwrap();
        let y = graph.relu("y", x).unwrap();
        graph.set_output(y).unwrap();
        coreai::capabilities().check(&graph).unwrap();
        assert!(coreai::emit(&graph).unwrap().contains(spelling));
    }
    let mut gather = Graph::new("gather_rejection");
    let data = gather
        .input("data", TensorType::new(DType::Float32, vec![3, 2]))
        .unwrap();
    let indices = gather
        .input("indices", TensorType::new(DType::Int32, vec![2]))
        .unwrap();
    let output = gather.gather("output", data, indices, 0).unwrap();
    gather.set_output(output).unwrap();
    assert!(coreai::emit(&gather).unwrap().contains("coreai.gather_nd("));

    let mut integers = Graph::new("integer_rejection");
    let ids = integers
        .input("ids", TensorType::new(DType::Int64, vec![2]))
        .unwrap();
    let doubled = integers.concat("doubled", vec![ids, ids], 0).unwrap();
    integers.set_output(doubled).unwrap();
    coreai::capabilities().check(&integers).unwrap();
    assert!(matches!(
        coreai::emit(&integers),
        Err(g0_ir::BackendError::UnsupportedDType { .. })
    ));

    let mut reversed = Graph::new("reverse_slice_rejection");
    let input = reversed
        .input("input", TensorType::new(DType::Float32, vec![5]))
        .unwrap();
    let output = reversed
        .slice("output", input, vec![-1], vec![-6], None, Some(vec![-2]))
        .unwrap();
    reversed.set_output(output).unwrap();
    assert!(matches!(
        coreai::emit(&reversed),
        Err(g0_ir::BackendError::UnsupportedOperation {
            operation: Operation::Slice,
            ..
        })
    ));

    let mut partial = Graph::new("reverse_slice_supported");
    let input = partial
        .input("input", TensorType::new(DType::Float32, vec![5]))
        .unwrap();
    let output = partial
        .slice("output", input, vec![-1], vec![0], None, Some(vec![-2]))
        .unwrap();
    partial.set_output(output).unwrap();
    assert!(coreai::emit(&partial).unwrap().contains("coreai.slice_("));
}

// verifies: REQ-COREAI-003
#[test]
fn coreai_optimizes_and_inlines_external_weights() {
    let mut graph = Graph::new("backend_constant");
    let input = graph
        .constant_f32(
            "input",
            TensorType::new(DType::Float32, vec![2]),
            vec![1.0, -2.0],
        )
        .unwrap();
    let output = graph.neg("output", input).unwrap();
    graph.set_output(output).unwrap();

    let unoptimized_coreai = coreai::emit_unoptimized(&graph).unwrap();
    assert!(unoptimized_coreai.contains("coreai.broadcasting_mul"));
    let optimized_coreai = coreai::emit(&graph).unwrap();
    assert!(optimized_coreai.contains("coreai.constant"));
    assert!(!optimized_coreai.contains("coreai.broadcasting_mul"));

    let directory =
        std::env::temp_dir().join(format!("g0_ir_coreai_weights_{}", std::process::id()));
    let _ = std::fs::remove_dir_all(&directory);
    std::fs::create_dir_all(&directory).unwrap();
    let mut builder = WeightPackageBuilder::new();
    builder
        .add(
            "w",
            WeightStorageDType::Float32,
            2,
            [1.0f32, 2.0f32]
                .into_iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<u8>>(),
        )
        .unwrap();
    let mut refs = builder.write_to(directory.join("model.girw")).unwrap();
    refs[0].package = "model.girw".to_string();
    let mut ext_graph = Graph::new("ext");
    let w = ext_graph
        .constant_external(
            "w",
            TensorType::new(DType::Float32, vec![2]),
            refs.pop().unwrap(),
        )
        .unwrap();
    ext_graph.set_output(w).unwrap();
    assert!(coreai::emit(&ext_graph).is_err());
    let code =
        coreai::emit_with_resolver(&ext_graph, &FileWeightResolver::new(&directory)).unwrap();
    assert!(code.contains("coreai.constant(np.array("));
    std::fs::remove_dir_all(directory).unwrap();

    let mut fused = Graph::new("fused");
    let scores = fused
        .input("scores", TensorType::new(DType::Float32, vec![2, 4]))
        .unwrap();
    let out = fused.masked_softmax("output", scores, -1, -1.0e9).unwrap();
    fused.set_output(out).unwrap();
    let _ = optimize_with_options(&fused, OptimizationOptions::all().with_fusions()).unwrap();
    assert!(coreai::emit_unoptimized(&fused).is_err());
}

// verifies: REQ-COREAI-003
#[test]
fn no_optimize_emits_the_graph_as_given() {
    let mut graph = Graph::new("dead_relu");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![1, 2]))
        .unwrap();
    let y = graph.relu("y", x).unwrap();
    graph.relu("dead", x).unwrap();
    graph.set_output(y).unwrap();

    let emitted = |options: EmitOptions| match coreai::CoreAiBackend.emit(&graph, &options).unwrap()
    {
        g0_ir::BackendOutput::Text(text) => text,
        other => panic!("unexpected output {other:?}"),
    };
    let optimized = emitted(EmitOptions::new());
    let unoptimized = emitted(EmitOptions::new().with_no_optimize(true));
    assert!(
        unoptimized.matches("coreai.relu(").count() > optimized.matches("coreai.relu(").count()
    );
}
