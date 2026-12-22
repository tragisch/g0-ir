//! The G0-IR JSON conformance fixtures of `spec/g0-ir-json.md`:
//! every document under `tests/fixtures/spec/valid` is read, validated and
//! written back byte for byte; every document under `invalid/<stage>` fails
//! at that stage.

use std::fs;
use std::path::PathBuf;

use g0_ir::serialization::json::{self, FORMAT_VERSION};
use g0_ir::{
    AttributeValue as A, DType, ExternalTensorData, Graph, GraphError, JsonError, NodeId,
    Operation, ReferenceExecutor, TensorData, TensorType, TensorValue, ValidationError as V,
    ValueId, WeightStorageDType,
};

/// The repository root: Cargo's manifest directory, or under Bazel the
/// runfiles directory the test runs in.
fn root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if manifest.join("tests/fixtures").is_dir() {
        manifest
    } else {
        PathBuf::from("crates/g0-ir")
    }
}

fn documents(directory: &str) -> Vec<(String, String)> {
    let mut paths = fs::read_dir(root().join("tests/fixtures/spec").join(directory))
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    paths.sort();
    assert!(paths.len() >= 4, "{directory} has {} fixtures", paths.len());
    paths
        .into_iter()
        .map(|path| {
            (
                path.file_name().unwrap().to_string_lossy().into_owned(),
                fs::read_to_string(&path).unwrap(),
            )
        })
        .collect()
}

// verifies: REQ-JSON-001
// clarifies: REQ-JSON-008
#[test]
fn valid_documents_validate_and_are_canonical() {
    for (name, text) in documents("valid") {
        let graph = json::from_json(&text).unwrap_or_else(|error| panic!("{name}: {error}"));
        graph
            .validate()
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        assert_eq!(format!("{}\n", json::to_json(&graph)), text, "{name}");
    }
}

// verifies: REQ-JSON-007
#[test]
fn unknown_members_are_dropped_without_losing_metadata() {
    let path = root().join("tests/fixtures/spec/valid/two_outputs_metadata.g0-ir.json");
    let canonical = fs::read_to_string(path).unwrap();
    let expected = json::from_json(&canonical).unwrap();
    assert_eq!(expected.metadata["org.example.author"], "G0-IR spec");
    assert_eq!(expected.nodes[0].metadata["org.example.role"], "features");
    for prefix in ["{", r#""nodes":[{"#, r#""values":[{"#, r#""tensor":{"#] {
        let extra = format!(r#"{prefix}"extension":{{"items":[true,null]}},"#);
        let extended = canonical.replacen(prefix, &extra, 1);
        assert_ne!(extended, canonical, "missing insertion point {prefix}");
        let graph = json::from_json(&extended).unwrap();
        assert_eq!(graph, expected, "{prefix}");
        assert_eq!(
            format!("{}\n", json::to_json(&graph)),
            canonical,
            "{prefix}"
        );
    }
}

// verifies: REQ-JSON-002
#[test]
fn parse_failures_are_not_json() {
    for (name, text) in documents("invalid/parse") {
        assert!(
            matches!(json::from_json(&text), Err(JsonError::Parse { .. })),
            "{name}: {:?}",
            json::from_json(&text).map(|_| ())
        );
    }
}

// verifies: REQ-JSON-003
#[test]
fn schema_failures_are_json_but_not_g0_ir_documents() {
    for (name, text) in documents("invalid/schema") {
        json::check_syntax(&text).unwrap_or_else(|error| panic!("{name}: {error}"));
        match json::from_json(&text) {
            Err(JsonError::Parse { .. }) | Ok(_) => panic!("{name}: expected a schema error"),
            Err(_) => {}
        }
    }
}

// verifies: REQ-JSON-004
#[test]
fn validation_failures_read_but_do_not_validate() {
    for (name, text) in documents("invalid/validation") {
        let graph = json::from_json(&text).unwrap_or_else(|error| panic!("{name}: {error}"));
        assert!(graph.validate().is_err(), "{name}");
    }
}

/// The JSON Schema is maintained by hand; it must name every operation and
/// dtype this crate knows, and the format version it writes.
// verifies: REQ-JSON-009
#[test]
fn the_json_schema_matches_the_implementation() {
    let schema = fs::read_to_string(root().join("spec/g0-ir-json.schema.json")).unwrap();
    json::check_syntax(&schema).unwrap();
    let quoted = |name: &str| format!("\"{name}\"");
    let section = |key: &str| {
        let start = schema
            .find(&format!("\"{key}\": {{"))
            .unwrap_or_else(|| panic!("schema has no `{key}`"));
        let end = start + schema[start..].find(']').unwrap();
        &schema[start..end]
    };
    let operations = section("operation");
    for operation in Operation::ALL {
        assert!(
            operations.contains(&quoted(operation.as_str())),
            "{operation}"
        );
    }
    assert_eq!(
        operations.matches('"').count() / 2 - 2,
        Operation::ALL.len()
    );
    let dtypes = section("dtype");
    for dtype in DType::ALL {
        assert!(dtypes.contains(&quoted(dtype.as_str())), "{dtype}");
    }
    assert_eq!(dtypes.matches('"').count() / 2 - 2, DType::ALL.len());
    let storage = section("storage_dtype");
    for dtype in WeightStorageDType::ALL {
        assert!(storage.contains(&quoted(dtype.as_str())), "{dtype}");
    }
    assert!(schema.contains(&format!(
        "\"format_version\": {{\n      \"const\": {FORMAT_VERSION}\n    }}"
    )));
    let state_pair = &schema[schema.find("\"state_pair\": {").unwrap()..];
    assert!(
        state_pair.contains("\"depth\": {"),
        "state_pair has no depth"
    );
    assert!(
        state_pair.contains("\"minimum\": 1,"),
        "depth must be at least 1"
    );
}

/// `recurrent_state_depth` delays its state by three steps: step `t` adds `x`
/// to the total written by step `t - 3`.
// clarifies: REQ-STA-002
#[test]
fn state_depth_fixture_is_a_delay_line() {
    let path = root().join("tests/fixtures/spec/valid/recurrent_state_depth.g0-ir.json");
    let graph = json::from_json(&fs::read_to_string(path).unwrap()).unwrap();
    assert_eq!(graph.state[0].depth, 3);
    let executor = ReferenceExecutor::new(graph).unwrap();
    let mut state = executor.initial_state().unwrap();
    for _ in 0..7 {
        let outputs = executor
            .execute_step(&mut state, &[TensorValue::F32(vec![1.0, 1.0])])
            .unwrap();
        assert!(outputs.is_empty());
    }
    // Totals written by steps 1..=7: 1 1 1 2 2 2 3. Step 8 reads step 5's.
    assert_eq!(state.values(), &[TensorValue::F32(vec![2.0, 2.0])]);
    assert_eq!(
        state.pending(0).unwrap(),
        vec![
            &TensorValue::F32(vec![2.0, 2.0]),
            &TensorValue::F32(vec![3.0, 3.0])
        ]
    );
}

/// The capability profile schema names every operation, dtype and rule.
// verifies: REQ-CAP-001
#[test]
fn the_capability_schema_matches_the_implementation() {
    let schema = fs::read_to_string(root().join("spec/capabilities.schema.json")).unwrap();
    json::check_syntax(&schema).unwrap();
    for operation in Operation::ALL {
        assert!(schema.contains(&format!("\"{operation}\"")), "{operation}");
    }
    for dtype in DType::ALL {
        assert!(schema.contains(&format!("\"{dtype}\"")), "{dtype}");
    }
    for rule in g0_ir::ProfileRule::ALL {
        assert_eq!(g0_ir::ProfileRule::from_name(rule.as_str()), Some(*rule));
        assert!(
            schema.contains(&format!("\"{}\"", rule.as_str())),
            "{rule:?}"
        );
    }
}

/// Templates (`dimensions`) read only once every dimension is bound; the
/// specialized graph validates and is an ordinary concrete document.
// clarifies: REQ-JSON-006
#[test]
fn templates_specialize_to_valid_concrete_documents() {
    let directory = root().join("tests/fixtures/spec/templates");
    let mut paths = fs::read_dir(directory)
        .unwrap()
        .map(|entry| entry.unwrap().path())
        .collect::<Vec<_>>();
    paths.sort();
    assert!(!paths.is_empty());
    for path in paths {
        let name = path.file_name().unwrap().to_string_lossy().into_owned();
        let text = fs::read_to_string(&path).unwrap();
        let dimensions = json::declared_dimensions(&text).unwrap();
        assert!(!dimensions.is_empty(), "{name} declares no dimensions");
        assert!(
            matches!(json::from_json(&text), Err(JsonError::Schema(_))),
            "{name}"
        );
        for size in [1, 3] {
            let bindings = dimensions
                .iter()
                .map(|dimension| (dimension.clone(), size))
                .collect();
            let graph = json::from_json_with_dimensions(&text, &bindings)
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            graph
                .validate()
                .unwrap_or_else(|error| panic!("{name}: {error}"));
            let written = json::to_json(&graph);
            assert_eq!(json::to_json(&json::from_json(&written).unwrap()), written);
        }
    }
}

// verifies: REQ-JSON-008
#[test]
fn canonical_root_order_matches_document_table() {
    let spec = fs::read_to_string(root().join("spec/g0-ir-json.md")).unwrap();
    let document = spec.split_once("\n## Document\n").unwrap().1;
    let members: Vec<_> = document
        .lines()
        .take_while(|line| !line.starts_with("## "))
        .filter_map(|line| {
            line.strip_prefix("| `")?
                .split_once('`')
                .map(|(key, _)| key)
        })
        .collect();
    assert_eq!(
        members,
        [
            "format_version",
            "opset_version",
            "name",
            "metadata",
            "inputs",
            "outputs",
            "state",
            "values",
            "nodes",
            "dimensions",
        ]
    );

    // In these fixtures the first occurrence of each member is at the root.
    for name in ["recurrent_state", "recurrent_state_depth", "minimal"] {
        let path = root().join(format!("tests/fixtures/spec/valid/{name}.g0-ir.json"));
        let graph = json::from_json(&fs::read_to_string(path).unwrap()).unwrap();
        let written = json::to_json(&graph);
        let mut previous = None;
        for key in &members {
            let position = written.find(&format!(r#""{key}":"#));
            if *key == "dimensions" || (*key == "state" && name == "minimal") {
                assert_eq!(position, None, "{name}: unexpected {key}");
            } else {
                assert!(position > previous, "{name}: missing or misplaced {key}");
                previous = position;
            }
        }
    }
}

// verifies: REQ-JSON-008
#[test]
fn reader_accepts_state_after_nodes_and_restores_canonical_bytes() {
    let path = root().join("tests/fixtures/spec/valid/recurrent_state.g0-ir.json");
    let canonical = fs::read_to_string(path).unwrap();
    let state = r#","state":[{"input":1,"output":0}]"#;
    let mut reordered = canonical.trim_end().replacen(state, "", 1);
    assert_eq!(reordered.pop(), Some('}'));
    reordered.push_str(state);
    reordered.push('}');
    assert_ne!(reordered, canonical.trim_end());
    let graph = json::from_json(&reordered).unwrap();
    graph.validate().unwrap();
    assert_eq!(graph, json::from_json(&canonical).unwrap());
    assert_eq!(format!("{}\n", json::to_json(&graph)), canonical);
}

// verifies: REQ-GRA-001
// verifies: REQ-GRA-002
// verifies: REQ-TYP-001
#[test]
fn builder_preserves_ports_identity_and_typed_annotations() {
    let mut g = Graph::new("ports");
    let t = TensorType::new(DType::Float32, [2, 3]).with_layout("NC");
    let x = g.input("x", t.clone()).unwrap();
    let y = g.input("y", t.clone()).unwrap();
    let z = g.add("z", y, x).unwrap();
    for v in [z, x, z] {
        g.set_output(v).unwrap();
    }
    assert_eq!(g.inputs, [x, y]);
    assert_eq!(g.outputs, [z, x]);
    assert_eq!(g.nodes[2].inputs, [y, x]);
    for (i, name) in ["x", "y", "z"].iter().enumerate() {
        let v = &g.values[i];
        assert_eq!((v.id, v.producer), (ValueId(i), Some(NodeId(i))));
        assert_eq!(g.nodes[i].id, NodeId(i));
        assert_eq!(g.nodes[i].outputs, [v.id]);
        assert_eq!(v.name.as_deref(), Some(*name));
        assert_eq!(g.nodes[i].name, v.name);
        assert_eq!(g.tensor(v.id).unwrap().name, v.name);
    }
    assert!(t.same_shape_and_dtype(g.tensor(x).unwrap()));
    assert_eq!(g.tensor(x).unwrap().layout.as_deref(), Some("NC"));
    g.outputs.push(z);
    g.metadata.insert("source".into(), "fixture".into());
    let node = &mut g.nodes[2];
    node.metadata.insert("role".into(), "sum".into());
    for (i, a) in [
        A::Int(1),
        A::Float(1.),
        A::Bool(true),
        A::String("v".into()),
        A::Ints(vec![1]),
        A::Floats(vec![0.5]),
    ]
    .into_iter()
    .enumerate()
    {
        node.attributes.insert(format!("extra{i}"), a);
    }
    g.validate().unwrap();
    assert_eq!(json::from_json(&json::to_json(&g)).unwrap(), g);
}

// verifies: REQ-GRA-003
#[test]
fn unknown_builder_input_leaves_graph_unchanged() {
    let mut g = Graph::new("atomic");
    let t = TensorType::new(DType::Float32, []);
    let x = g.input("x", t.clone()).unwrap();
    let before = g.clone();
    let bad = ValueId(9);
    assert_eq!(g.tensor(bad), Err(GraphError::UnknownValue(bad)));
    assert_eq!(g.set_output(bad), Err(GraphError::UnknownValue(bad)));
    assert_eq!(
        g.operation("p", Operation::Pow, [x, bad], t, Default::default()),
        Err(GraphError::UnknownValue(bad))
    );
    assert_eq!(g, before);
}

// verifies: REQ-VAL-001
// verifies: REQ-VAL-002
// verifies: REQ-VAL-003
// verifies: REQ-DYN-001
#[test]
fn edited_graph_checks_references_ownership_and_cycles() {
    let mut g = Graph::new("edges");
    let x = g.input("x", TensorType::new(DType::Float32, [2])).unwrap();
    let y = g.add("y", x, x).unwrap();
    let z = g.relu("z", y).unwrap();
    g.set_output(z).unwrap();
    let check = |edit: fn(&mut Graph)| {
        let mut copy = g.clone();
        edit(&mut copy);
        copy.validate().unwrap_err()
    };
    assert_eq!(
        g0_ir::validation::topological_order(&g).unwrap(),
        [NodeId(0), NodeId(1), NodeId(2)]
    );
    assert_eq!(
        check(|g| g.nodes[1].inputs[0] = ValueId(9)),
        V::UnknownInput {
            node: NodeId(1),
            value: ValueId(9)
        }
    );
    assert_eq!(
        check(|g| g.nodes[1].outputs[0] = ValueId(9)),
        V::UnknownOutput {
            node: NodeId(1),
            value: ValueId(9)
        }
    );
    for producer in [None, Some(NodeId(0)), Some(NodeId(9))] {
        let mut copy = g.clone();
        copy.values[1].producer = producer;
        assert_eq!(copy.validate(), Err(V::MissingProducer { value: y }));
    }
    assert_eq!(check(|g| g.nodes[1].inputs[0] = ValueId(1)), V::Cycle);
    assert_eq!(check(|g| g.nodes[1].inputs[0] = ValueId(2)), V::Cycle);
    for (field, edit) in [
        (
            "inputs",
            (|g: &mut Graph| g.inputs[0] = ValueId(9)) as fn(&mut Graph),
        ),
        ("outputs", |g| g.outputs[0] = ValueId(9)),
        ("nodes", |g| g.nodes[0].id = NodeId(9)),
        ("values", |g| g.values[0].id = ValueId(9)),
    ] {
        assert_eq!(
            check(edit),
            V::InvalidGraphReference {
                field,
                index: 0,
                id: 9
            }
        );
    }
}

// verifies: REQ-TYP-002
// verifies: REQ-TYP-003
#[test]
fn logical_names_and_static_element_counts() {
    let names = [
        "float16", "bfloat16", "float32", "float64", "int8", "uint8", "int32", "int64", "bool",
    ];
    assert_eq!(DType::ALL.len(), names.len());
    for (dtype, name) in DType::ALL.iter().zip(names) {
        assert_eq!(dtype.as_str(), name);
        assert_eq!(DType::from_str(name).as_ref(), Some(dtype));
    }
    assert_eq!(DType::from_str("Float32"), None);
    let mut g = Graph::new("counts");
    for (shape, n) in [(vec![], 1), (vec![2, 0, 3], 0), (vec![2, 3], 6)] {
        let t = TensorType::new(DType::Float32, shape);
        let before = g.clone();
        assert_eq!(
            g.constant_f32("bad", t.clone(), vec![0.; n + 1]),
            Err(GraphError::InvalidConstantData {
                expected: n,
                actual: n + 1
            })
        );
        assert_eq!(g, before);
        g.constant_f32("c", t, vec![0.; n]).unwrap();
    }
    g.validate().unwrap();
}

// verifies: REQ-VAL-004
#[test]
fn inline_payloads_match_their_constant() {
    let mut g = Graph::new("payload");
    let t = TensorType::new(DType::Int32, []);
    let v = g
        .constant_i64("i", t.clone(), vec![i32::MAX as i64])
        .unwrap();
    let x = g.input("x", t).unwrap();
    g.validate().unwrap();
    for (data, error) in [
        (
            TensorData::Int64(vec![i32::MAX as i64 + 1]),
            V::InvalidConstantDataType { value: v },
        ),
        (
            TensorData::Bool(vec![true]),
            V::InvalidConstantDataType { value: v },
        ),
        (
            TensorData::Int64(vec![]),
            V::InvalidConstantDataLength {
                value: v,
                expected: 1,
                actual: 0,
            },
        ),
    ] {
        g.values[v.0].data = Some(data);
        assert_eq!(g.validate(), Err(error));
    }
    for (dtype, data) in [
        (DType::Float32, TensorData::Float32(vec![f32::NAN])),
        (DType::Float64, TensorData::Float64(vec![f64::INFINITY])),
    ] {
        g.values[v.0].tensor.dtype = dtype;
        g.values[v.0].data = Some(data);
        assert_eq!(g.validate(), Err(V::NonFiniteConstantData { value: v }));
    }
    g.values[v.0].data = None;
    g.values[x.0].data = Some(TensorData::Int64(vec![1]));
    assert_eq!(g.validate(), Err(V::ConstantDataOnNonConstant { value: x }));
}

// verifies: REQ-VAL-005
#[test]
fn external_descriptor_is_checked_without_io() {
    let mut g = Graph::new("external");
    let v = g
        .constant_external(
            "c",
            TensorType::new(DType::Float32, [2]),
            ExternalTensorData {
                package: "absent.girw".into(),
                offset: 64,
                byte_length: 8,
                element_count: 2,
                storage_dtype: WeightStorageDType::Float32,
            },
        )
        .unwrap();
    g.validate().unwrap();
    let check = |edit: fn(&mut ExternalTensorData)| {
        let mut copy = g.clone();
        let Some(TensorData::External(data)) = &mut copy.values[v.0].data else {
            unreachable!()
        };
        edit(data);
        copy.validate().unwrap_err()
    };
    assert_eq!(
        check(|d| d.package.clear()),
        V::InvalidExternalPackageReference { value: v }
    );
    assert_eq!(
        check(|d| d.element_count = 1),
        V::InvalidExternalElementCount {
            value: v,
            expected: 2,
            actual: 1
        }
    );
    assert_eq!(
        check(|d| d.byte_length = 4),
        V::InvalidExternalDataLength {
            value: v,
            expected: 8,
            actual: 4
        }
    );
    assert!(
        matches!(check(|d| {d.storage_dtype=WeightStorageDType::Float64; d.byte_length=16}), V::InvalidExternalStorageDType {value,..} if value==v)
    );
}

// verifies: REQ-VAL-006
#[test]
fn structural_failures_identify_the_bad_node() {
    let mut g = Graph::new("versions");
    let x = g.input("x", TensorType::new(DType::Float32, [2])).unwrap();
    g.neg("minus", x).unwrap();
    g.validate().unwrap();
    for version in [0, 6] {
        g.opset_version = version;
        assert_eq!(g.validate(), Err(V::UnsupportedOpsetVersion { version }));
    }
    let node = NodeId(1);
    g.opset_version = 1;
    assert_eq!(
        g.validate(),
        Err(V::InvalidAttribute {
            node,
            name: "opset_version".into()
        })
    );
    g.opset_version = 2;
    g.nodes[1].inputs.clear();
    assert_eq!(
        g.validate(),
        Err(V::WrongInputCount {
            node,
            expected: 1,
            actual: 0
        })
    );
    g.nodes[1].inputs.push(x);
    g.nodes[1].outputs.clear();
    assert_eq!(
        g.validate(),
        Err(V::WrongOutputCount {
            node,
            expected: 1,
            actual: 0
        })
    );
}
