use g0_ir::serialization::json;
use g0_ir::{
    DType, Graph, ReferenceExecutor, RuntimeDimension, RuntimeGraph, RuntimeSession, RuntimeTensor,
    TensorType, TensorValue,
};

fn tensor(shape: &[usize], value: TensorValue) -> RuntimeTensor {
    let dtype = match &value {
        TensorValue::F32(_) => DType::Float32,
        TensorValue::Bool(_) => DType::Bool,
        TensorValue::I64(_) => DType::Int64,
        _ => panic!("unsupported test storage"),
    };
    RuntimeTensor {
        dtype,
        shape: shape.to_vec(),
        value,
    }
}

fn floats(shape: &[usize], offset: usize) -> RuntimeTensor {
    let n: usize = shape.iter().product();
    tensor(
        shape,
        TensorValue::F32(
            (0..n)
                .map(|i| ((i + offset) % 17) as f32 / 10.0 - 0.8)
                .collect(),
        ),
    )
}

// Form the runtime wire document from an independently constructed static
// graph. Only tensor shape annotations and selected integer attributes change.
fn document(graph: &Graph, bounds: &str, specs: &[(&str, &str)]) -> String {
    let mut source = json::to_json(graph);
    for (name, shape) in specs {
        let marker = format!("\"name\":\"{name}\",\"producer\":");
        let pos = source.find(&marker).unwrap();
        let start = pos + source[pos..].find("\"shape\":").unwrap() + "\"shape\":".len();
        let end = start + source[start..].find(']').unwrap() + 1;
        source.replace_range(start..end, shape);
    }
    format!(r#"{{"runtime_version":1,"dimensions":{bounds},"graph":{source}}}"#)
}

fn static_result(graph: Graph, inputs: &[RuntimeTensor]) -> Vec<RuntimeTensor> {
    let executor = ReferenceExecutor::new(graph).unwrap();
    let values: Vec<_> = inputs.iter().map(|x| x.value.clone()).collect();
    let output = executor.execute_typed_outputs_positional(&values).unwrap();
    executor
        .graph()
        .outputs
        .iter()
        .zip(output)
        .map(|(id, value)| {
            let t = &executor.graph().values[id.0].tensor;
            RuntimeTensor {
                dtype: t.dtype.clone(),
                shape: t.shape.clone(),
                value,
            }
        })
        .collect()
}

fn attention(b: usize, q: usize, s: usize) -> Graph {
    let mut graph = Graph::new("attention");
    let queries = graph
        .input("Q", TensorType::new(DType::Float32, [b, q, 4]))
        .unwrap();
    let cache = graph
        .input("V", TensorType::new(DType::Float32, [b, s, 4]))
        .unwrap();
    let mask = graph
        .input("mask", TensorType::new(DType::Bool, [b, 1, s]))
        .unwrap();
    let t = graph.transpose("keys", cache, [0, 2, 1]).unwrap();
    let scores = graph.matmul("scores", queries, t).unwrap();
    let negative = graph
        .constant_f32("negative", TensorType::new(DType::Float32, []), vec![-1e9])
        .unwrap();
    let masked = graph
        .where_select("masked", mask, scores, negative)
        .unwrap();
    let probs = graph.softmax("probs", masked).unwrap();
    let out = graph.matmul("output", probs, cache).unwrap();
    graph.set_output(out).unwrap();
    graph
}

fn attention_model() -> RuntimeGraph {
    RuntimeGraph::from_json(&document(
        &attention(1, 2, 3),
        r#"{"B":{"min":1,"max":8},"Q":{"min":1,"max":16},"S":{"min":1,"max":32}}"#,
        &[
            ("Q", r#"["B","Q",4]"#),
            ("V", r#"["B","S",4]"#),
            ("mask", r#"["B",1,"S"]"#),
            ("keys", r#"[null,4,null]"#),
            ("scores", r#"[null,null,null]"#),
            ("masked", r#"[null,null,null]"#),
            ("probs", r#"[null,null,null]"#),
            ("output", r#"["B","Q",4]"#),
        ],
    ))
    .unwrap()
}

fn attention_inputs(b: usize, q: usize, s: usize) -> Vec<RuntimeTensor> {
    vec![
        floats(&[b, q, 4], 0),
        floats(&[b, s, 4], 3),
        tensor(&[b, 1, s], TensorValue::Bool(vec![true; b * s])),
    ]
}

// verifies: REQ-DYN-005
#[test]
fn repeated_variable_attention_matches_independent_static_models() {
    let mut session = RuntimeSession::new(attention_model());
    for (b, s) in [(1, 3), (4, 7), (2, 1), (1, 3)] {
        let inputs = attention_inputs(b, s, s);
        let expected = static_result(attention(b, s, s), &inputs);
        assert_eq!(session.execute(&inputs).unwrap(), expected);
    }
    assert_eq!(session.cached_plans(), 3);
    assert_eq!(session.prepared_plan_count(), 3);
}

// verifies: REQ-ONNX-007
// verifies: REQ-PREP-001
#[test]
fn imported_attention_reuses_session_and_matches_onnx_runtime() {
    let model = RuntimeGraph::from_json(include_str!("fixtures/runtime-attention.json")).unwrap();
    let mut session = RuntimeSession::new(model);
    let references = include_str!("fixtures/runtime-attention-ort.txt").lines();
    for ((b, s), reference) in [(1, 3), (4, 7), (2, 1), (1, 3)].into_iter().zip(references) {
        let input = tensor(
            &[b, s, 4],
            TensorValue::F32((0..b * s * 4).map(|i| i as f32 / 10.0 - 1.0).collect()),
        );
        let result = session.execute(&[input.clone(), input]).unwrap();
        assert_eq!(result[0].shape, [b, s, 4]);
        assert_eq!(result[0].dtype, DType::Float32);
        let expected = reference
            .split_whitespace()
            .map(|value| value.parse::<f32>().unwrap());
        let actual = result[0].value.as_f32().unwrap();
        assert_eq!(reference.split_whitespace().count(), actual.len());
        for (a, e) in actual.iter().zip(expected) {
            assert!((a - e).abs() <= 1e-5 + 1e-5 * e.abs(), "{a} != {e}");
        }
    }
    assert_eq!(session.prepared_plan_count(), 3);
}

// verifies: REQ-DYN-007
#[test]
fn padded_batches_and_explicit_cache_decode_match_static_execution() {
    let mut session = RuntimeSession::new(attention_model());
    for lengths in [[4, 2], [3, 1]] {
        let s = lengths[0];
        let mut inputs = attention_inputs(2, 1, s);
        let mut mask = vec![true; 2 * s];
        mask[s + lengths[1]..].fill(false);
        inputs[2] = tensor(&[2, 1, s], TensorValue::Bool(mask));
        let batch = session.execute(&inputs).unwrap();
        let values = batch[0].value.as_f32().unwrap();
        for (i, len) in lengths.into_iter().enumerate() {
            let q = inputs[0].value.as_f32().unwrap()[i * 4..(i + 1) * 4].to_vec();
            let v = inputs[1].value.as_f32().unwrap()[i * s * 4..(i * s + len) * 4].to_vec();
            let single = vec![
                tensor(&[1, 1, 4], TensorValue::F32(q)),
                tensor(&[1, len, 4], TensorValue::F32(v)),
                tensor(&[1, 1, len], TensorValue::Bool(vec![true; len])),
            ];
            let reference = static_result(attention(1, 1, len), &single);
            for (a, b) in values[i * 4..(i + 1) * 4]
                .iter()
                .zip(reference[0].value.as_f32().unwrap())
            {
                assert!((a - b).abs() < 1e-6);
            }
        }
    }
    let mut cache = floats(&[1, 3, 4], 0).value.as_f32().unwrap().to_vec();
    for step in 0..4 {
        cache.extend(floats(&[1, 1, 4], step + 9).value.as_f32().unwrap());
        let s = cache.len() / 4;
        let inputs = vec![
            floats(&[1, 1, 4], step),
            tensor(&[1, s, 4], TensorValue::F32(cache.clone())),
            tensor(&[1, 1, s], TensorValue::Bool(vec![true; s])),
        ];
        assert_eq!(
            session.execute(&inputs).unwrap(),
            static_result(attention(1, 1, s), &inputs)
        );
    }
}

fn decode_graph(s: usize) -> Graph {
    let mut graph = Graph::new("decode");
    let old = graph
        .input("past", TensorType::new(DType::Float32, [1, s, 4]))
        .unwrap();
    let new = graph
        .input("token", TensorType::new(DType::Float32, [1, 1, 4]))
        .unwrap();
    let cache = graph.concat("cache", vec![old, new], 1).unwrap();
    let keys = graph.transpose("keys", cache, [0, 2, 1]).unwrap();
    let scores = graph.matmul("scores", new, keys).unwrap();
    let probs = graph.softmax("probs", scores).unwrap();
    let output = graph.matmul("output", probs, cache).unwrap();
    graph.set_output(output).unwrap();
    graph.set_output(cache).unwrap();
    graph
}

// verifies: REQ-DYN-007
#[test]
fn decoding_returns_explicit_growing_cache() {
    let model = RuntimeGraph::from_json(&document(
        &decode_graph(1),
        r#"{"S":{}}"#,
        &[
            ("past", r#"[1,"S",4]"#),
            ("cache", r#"[1,"S+1",4]"#),
            ("keys", r#"[1,4,"S+1"]"#),
            ("scores", r#"[1,1,"S+1"]"#),
            ("probs", r#"[1,1,"S+1"]"#),
        ],
    ))
    .unwrap();
    let mut session = RuntimeSession::new(model);
    let mut past = floats(&[1, 0, 4], 0);
    for s in 0..5 {
        let inputs = [past, floats(&[1, 1, 4], s)];
        let actual = session.execute(&inputs).unwrap();
        assert_eq!(actual, static_result(decode_graph(s), &inputs));
        past = actual[1].clone();
        assert_eq!(past.shape, [1, s + 1, 4]);
    }
}

fn shape_pipeline(b: usize) -> Graph {
    let mut graph = Graph::new("shape_pipeline");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [b, 2, 2]))
        .unwrap();
    let flat = graph.reshape("flat", x, [b, 4]).unwrap();
    let trans = graph.transpose("trans", flat, [1, 0]).unwrap();
    let joined = graph.concat("joined", vec![trans, trans], 1).unwrap();
    let indices = graph
        .constant_i64("indices", TensorType::new(DType::Int64, [2]), vec![0, 2])
        .unwrap();
    let selected = graph.gather("selected", joined, indices, 0).unwrap();
    let slice = graph
        .slice("slice", selected, [0], [b as i64], Some(vec![1]), None)
        .unwrap();
    let sum = graph.reduce_sum("sum", slice, [0], false).unwrap();
    let out = graph.softmax("out", sum).unwrap();
    graph.set_output(out).unwrap();
    graph
}

// verifies: REQ-DYN-006
#[test]
fn dynamic_shape_operations_infer_and_validate_concrete_shapes() {
    let wire = document(
        &shape_pipeline(2),
        r#"{"B":{"min":1}}"#,
        &[
            ("x", r#"["B",2,2]"#),
            ("flat", r#"["B",4]"#),
            ("trans", r#"[4,null]"#),
            ("joined", r#"[4,"B*2"]"#),
            ("selected", r#"[2,null]"#),
            ("slice", r#"[2,"B"]"#),
            ("sum", r#"[null]"#),
            ("out", r#"["B"]"#),
        ],
    )
    .replace(
        r#""attributes":{"shape":[2,4]}"#,
        r#""attributes":{"shape":["B",4]}"#,
    )
    .replace(r#""ends":[2]"#, r#""ends":["B"]"#);
    let model = RuntimeGraph::from_json(&wire).unwrap();
    let mut session = RuntimeSession::new(model);
    for b in [1, 4, 7] {
        let inputs = [floats(&[b, 2, 2], 0)];
        assert_eq!(
            session.execute(&inputs).unwrap(),
            static_result(shape_pipeline(b), &inputs)
        );
    }
    let invalid =
        RuntimeGraph::from_json(&wire.replace(r#""shape":["B",4]}"#, r#""shape":["B",5]}"#))
            .unwrap();
    assert!(invalid.specialize(&[vec![3, 2, 2]]).is_err());
}

fn identity_model(shape: &str, bounds: &str) -> RuntimeGraph {
    let mut graph = Graph::new("identity");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [1, 4]))
        .unwrap();
    graph.set_output(x).unwrap();
    RuntimeGraph::from_json(&document(&graph, bounds, &[("x", shape)])).unwrap()
}

// verifies: REQ-DYN-005
// verifies: REQ-ONNX-006
#[test]
fn fixed_zero_unknown_and_symbol_constraints_are_distinct() {
    let zero = identity_model("[0,4]", "{}");
    let unknown = identity_model("[null,4]", "{}");
    let named = identity_model(r#"["B",4]"#, r#"{"B":{"min":0,"max":4}}"#);
    assert_eq!(
        zero.input_shapes().next().unwrap()[0],
        RuntimeDimension::Fixed(0)
    );
    assert_eq!(
        unknown.input_shapes().next().unwrap()[0],
        RuntimeDimension::Unknown
    );
    assert_eq!(
        named.input_shapes().next().unwrap()[0],
        RuntimeDimension::Expression("B".into())
    );
    assert!(zero
        .specialize(&[vec![1, 4]])
        .unwrap_err()
        .to_string()
        .contains("dimension 0"));
    for runtime in [zero, unknown, named.clone()] {
        assert_eq!(
            RuntimeSession::new(runtime)
                .execute(&[floats(&[0, 4], 0)])
                .unwrap()[0]
                .shape,
            [0, 4]
        );
    }
    assert!(named
        .specialize(&[vec![5, 4]])
        .unwrap_err()
        .to_string()
        .contains("bounds"));
    let model = attention_model();
    let bad = model
        .specialize(&[vec![1, 3, 4], vec![2, 3, 4], vec![1, 1, 3]])
        .unwrap_err();
    assert!(bad.to_string().contains("conflicting `B`"), "{bad}");
    let overflow = identity_model("[null,4]", "{}")
        .specialize(&[vec![usize::MAX, 4]])
        .unwrap_err();
    assert!(overflow.to_string().contains("overflows"));

    let mut graph = Graph::new("expression");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [2, 10]))
        .unwrap();
    graph.set_output(x).unwrap();
    let model =
        RuntimeGraph::from_json(&document(&graph, r#"{"B":{}}"#, &[("x", r#"["B","B*5"]"#)]))
            .unwrap();
    assert!(model.specialize(&[vec![3, 15]]).is_ok());
    assert!(model
        .specialize(&[vec![3, 14]])
        .unwrap_err()
        .to_string()
        .contains("dimension 1"));
}

// verifies: REQ-DYN-006
// verifies: REQ-ONNX-007
// verifies: REQ-PREP-002
#[test]
fn plan_retention_is_bounded_across_one_thousand_invocations() {
    let model = identity_model(r#"["B",4]"#, r#"{"B":{}}"#);
    let mut session = RuntimeSession::new(model);
    for i in 0..1000 {
        let input = floats(&[i % 32, 4], i);
        assert_eq!(
            session.execute(std::slice::from_ref(&input)).unwrap(),
            vec![input]
        );
        assert!(session.cached_plans() <= RuntimeSession::MAX_CACHED_PLANS);
    }
    assert_eq!(session.prepared_plan_count(), 1000);
    let input = floats(&[7, 4], 1);
    session.execute(&[input]).unwrap();
    assert_eq!(session.prepared_plan_count(), 1000);
}

// verifies: REQ-PREP-002
#[test]
fn runtime_cache_uses_all_ports_and_evicts_least_recently_used() {
    let mut session = RuntimeSession::new(attention_model());
    let run = |session: &mut RuntimeSession, s| {
        let inputs = attention_inputs(1, 2, s);
        assert_eq!(
            session.execute(&inputs).unwrap(),
            static_result(attention(1, 2, s), &inputs)
        );
    };
    for s in 1..=8 {
        run(&mut session, s);
    }
    run(&mut session, 1);
    run(&mut session, 9);
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (8, 9)
    );
    run(&mut session, 1);
    assert_eq!(session.prepared_plan_count(), 9);
    run(&mut session, 2);
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (8, 10)
    );
    let mut other = RuntimeSession::new(attention_model());
    assert_eq!((other.cached_plans(), other.prepared_plan_count()), (0, 0));
    run(&mut other, 2);
    assert_eq!(other.prepared_plan_count(), 1);
}

// verifies: REQ-PREP-003
#[test]
fn rejected_binding_preserves_full_cache_and_eviction_order() {
    let mut session = RuntimeSession::new(attention_model());
    for s in 1..=8 {
        session.execute(&attention_inputs(1, 2, s)).unwrap();
    }
    let mut bad = attention_inputs(1, 2, 1);
    bad[2] = tensor(&[1, 1, 2], TensorValue::Bool(vec![true; 2]));
    assert!(session
        .execute(&bad)
        .unwrap_err()
        .to_string()
        .contains("conflicting"));
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (8, 8)
    );
    session.execute(&attention_inputs(1, 2, 9)).unwrap();
    session.execute(&attention_inputs(1, 2, 2)).unwrap();
    assert_eq!(session.prepared_plan_count(), 9);
    let inputs = attention_inputs(1, 2, 1);
    assert_eq!(
        session.execute(&inputs).unwrap(),
        static_result(attention(1, 2, 1), &inputs)
    );
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (8, 10)
    );
}

// verifies: REQ-PREP-003
#[test]
fn failed_specialization_preserves_full_cache() {
    let model = RuntimeGraph::from_json(&document(
        &attention(1, 2, 3),
        r#"{"B":{},"Q":{},"S":{}}"#,
        &[
            ("Q", r#"["B","Q",4]"#),
            ("V", r#"["B","S",4]"#),
            ("mask", r#"["B",1,null]"#),
            ("keys", r#"[null,4,null]"#),
            ("scores", r#"[null,null,null]"#),
            ("masked", r#"[null,null,null]"#),
            ("probs", r#"[null,null,null]"#),
            ("output", r#"["B","Q",4]"#),
        ],
    ))
    .unwrap();
    let mut session = RuntimeSession::new(model);
    for s in 1..=8 {
        session.execute(&attention_inputs(1, 2, s)).unwrap();
    }
    let mut bad = attention_inputs(1, 2, 3);
    bad[2] = tensor(&[1, 1, 5], TensorValue::Bool(vec![true; 5]));
    assert!(session
        .execute(&bad)
        .unwrap_err()
        .to_string()
        .contains("cannot broadcast"));
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (8, 8)
    );
    session.execute(&attention_inputs(1, 2, 9)).unwrap();
    session.execute(&attention_inputs(1, 2, 2)).unwrap();
    assert_eq!(session.prepared_plan_count(), 9);
    let inputs = attention_inputs(1, 2, 1);
    assert_eq!(
        session.execute(&inputs).unwrap(),
        static_result(attention(1, 2, 1), &inputs)
    );
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (8, 10)
    );
}

// verifies: REQ-PREP-001
// verifies: REQ-PREP-003
#[test]
fn runtime_preparation_and_execution_failures_have_distinct_cache_effects() {
    use g0_ir::weights::{WeightPackageError, WeightResolver};
    use g0_ir::{ExternalTensorData, WeightStorageDType};
    use std::{cell::Cell, rc::Rc};

    struct Resolver(Rc<Cell<bool>>);
    impl WeightResolver for Resolver {
        fn resolve(&self, _: &ExternalTensorData) -> Result<Vec<u8>, WeightPackageError> {
            if self.0.get() {
                Ok(2.0f32.to_le_bytes().to_vec())
            } else {
                Err(WeightPackageError::InvalidEntry(
                    "test weight unavailable".into(),
                ))
            }
        }
    }

    let mut graph = Graph::new("external");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [1, 4]))
        .unwrap();
    let w = graph
        .constant_external(
            "w",
            TensorType::new(DType::Float32, []),
            ExternalTensorData {
                package: "weights.girw".into(),
                offset: 0,
                byte_length: 4,
                element_count: 1,
                storage_dtype: WeightStorageDType::Float32,
            },
        )
        .unwrap();
    let y = graph.add("y", x, w).unwrap();
    graph.set_output(y).unwrap();
    let wire = document(
        &graph,
        r#"{"B":{}}"#,
        &[("x", r#"["B",4]"#), ("y", r#"["B",4]"#)],
    );
    let inputs = [floats(&[2, 4], 0)];
    let mut without = RuntimeSession::new(RuntimeGraph::from_json(&wire).unwrap());
    assert!(without.execute(&inputs).is_err());
    assert_eq!(
        (without.cached_plans(), without.prepared_plan_count()),
        (0, 0)
    );

    let available = Rc::new(Cell::new(false));
    let mut session = RuntimeSession::with_resolver(
        RuntimeGraph::from_json(&wire).unwrap(),
        Resolver(available.clone()),
    );
    assert!(session
        .execute(&inputs)
        .unwrap_err()
        .to_string()
        .contains("test weight unavailable"));
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (1, 1)
    );
    available.set(true);
    for b in [2, 3, 2] {
        let input = [floats(&[b, 4], 0)];
        let actual = session.execute(&input).unwrap();
        let expected = tensor(
            &[b, 4],
            TensorValue::F32(
                input[0]
                    .value
                    .as_f32()
                    .unwrap()
                    .iter()
                    .map(|x| x + 2.0)
                    .collect(),
            ),
        );
        assert_eq!(actual, vec![expected]);
    }
    assert_eq!(
        (session.cached_plans(), session.prepared_plan_count()),
        (2, 2)
    );
}

// verifies: REQ-DYN-007
#[test]
fn runtime_cli_checks_specializes_runs_and_rejects_static_backend() {
    let mut graph = Graph::new("runtime_cli");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [1, 4]))
        .unwrap();
    let y = graph.relu("y", x).unwrap();
    graph.set_output(y).unwrap();
    let wire = document(
        &graph,
        r#"{"B":{}}"#,
        &[("x", r#"["B",4]"#), ("y", r#"["B",4]"#)],
    );
    assert!(matches!(
        json::from_json(&wire),
        Err(json::JsonError::RuntimeModel)
    ));
    assert_eq!(
        json::declared_dimensions(&wire),
        Err(json::JsonError::RuntimeModel)
    );
    assert!(matches!(
        json::from_json_with_dimensions(&wire, &std::collections::BTreeMap::new()),
        Err(json::JsonError::RuntimeModel)
    ));
    let cli = |args: &[&str]| {
        g0_ir::cli::run_with_loader(
            &args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>(),
            |_| Ok(wire.clone()),
        )
    };
    assert_eq!(cli(&["check", "runtime.json"]).unwrap(), "ok\n");
    let out = cli(&[
        "run",
        "runtime.json",
        "--shape",
        "x=2,4",
        "--input",
        "x=-1,2,-3,4,0,1,-2,3",
    ])
    .unwrap();
    assert_eq!(out, "y (float32 [2, 4]): [0, 2, 0, 4, 0, 1, 0, 3]\n");
    let concrete = cli(&["json", "runtime.json", "--shape", "x=2,4"]).unwrap();
    let concrete = json::from_json(&concrete).unwrap();
    assert_eq!(concrete.values[y.0].tensor.shape, [2, 4]);
    assert!(cli(&["rust", "runtime.json"])
        .unwrap_err()
        .contains("runtime model requires runtime-aware"));
    assert!(cli(&["run", "runtime.json", "--input", "x=1,2,3,4"])
        .unwrap_err()
        .contains("missing --shape"));
    let static_profile = g0_ir::Capabilities::new("static");
    assert!(!static_profile
        .to_profile_json()
        .contains("runtime_versions"));
    let mut runtime_profile = static_profile;
    runtime_profile.runtime_versions = vec![1];
    let parsed =
        g0_ir::Capabilities::from_profile_json(&runtime_profile.to_profile_json()).unwrap();
    assert_eq!(parsed.runtime_versions, vec![1]);
}

// verifies: REQ-ONNX-007
#[test]
fn runtime_reshape_infers_extent_and_rejects_zero_ambiguity() {
    let mut graph = Graph::new("reshape");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [2, 3, 4]))
        .unwrap();
    let y = graph.reshape("y", x, [2, 12]).unwrap();
    graph.set_output(y).unwrap();
    let wire = document(
        &graph,
        r#"{"B":{},"S":{}}"#,
        &[("x", r#"["B","S",4]"#), ("y", r#"["B",null]"#)],
    )
    .replace(
        r#""attributes":{"shape":[2,12]}"#,
        r#""attributes":{"shape":[0,-1],"reshape_mode":"copy_zero"}"#,
    );
    let model = RuntimeGraph::from_json(&wire).unwrap();
    assert_eq!(
        model.specialize(&[vec![3, 5, 4]]).unwrap().values[y.0]
            .tensor
            .shape,
        [3, 20]
    );
    assert!(model
        .specialize(&[vec![0, 5, 4]])
        .unwrap_err()
        .to_string()
        .contains("ambiguous"));
    let literal = wire.replace("copy_zero", "literal_zero");
    let literal = RuntimeGraph::from_json(&literal).unwrap();
    assert!(literal
        .specialize(&[vec![3, 5, 4]])
        .unwrap_err()
        .to_string()
        .contains("ambiguous"));
}

fn scan_document(body: &Graph, length: &str) -> String {
    format!(
        r#"{{"runtime_version":2,"name":"scan","inputs":["initial","sequence"],"outputs":["final","samples"],"length":{length},"body":{}}}"#,
        json::to_json(body)
    )
}

// verifies: REQ-DYN-009
// verifies: REQ-DYN-011
// verifies: REQ-ONNX-008
#[test]
fn scan_reuses_prepared_cell_with_explicit_carry_and_budget() {
    let mut body = Graph::new("rnn_cell");
    let h = body
        .input("h", TensorType::new(DType::Float32, [1, 2]))
        .unwrap();
    let x = body
        .input("x", TensorType::new(DType::Float32, [1, 2]))
        .unwrap();
    let sum = body.add("sum", h, x).unwrap();
    let next = body.tanh("next", sum).unwrap();
    let zero = body
        .constant_f32("zero", TensorType::new(DType::Float32, []), vec![0.])
        .unwrap();
    let sample = body.add("sample", next, zero).unwrap();
    body.set_output(next).unwrap();
    body.set_output(sample).unwrap();
    let wire = scan_document(&body, r#""steps""#);
    assert!(matches!(
        json::from_json(&wire),
        Err(json::JsonError::RuntimeModel)
    ));
    assert_eq!(
        json::declared_dimensions(&wire),
        Err(json::JsonError::RuntimeModel)
    );
    let session = g0_ir::ScanSession::new(g0_ir::ScanModel::from_json(&wire).unwrap()).unwrap();
    for steps in [0, 1, 13, 1000, 1] {
        let carry = tensor(&[1, 2], TensorValue::F32(vec![0.2, -0.3]));
        let sequence = floats(&[steps, 1, 2], 0);
        let mut h = vec![0.2f32, -0.3];
        let mut expected = Vec::new();
        for x in sequence.value.as_f32().unwrap().chunks_exact(2) {
            for i in 0..2 {
                h[i] = (h[i] + x[i]).tanh();
            }
            expected.extend_from_slice(&h);
        }
        let inputs = [carry, sequence];
        let outputs = session.execute(&inputs, 1000).unwrap();
        assert_eq!(outputs[0].value, TensorValue::F32(h));
        assert_eq!(outputs[1].shape, [steps, 1, 2]);
        assert_eq!(outputs[1].value, TensorValue::F32(expected));
        if steps > 0 {
            assert!(session
                .execute(&inputs, steps - 1)
                .unwrap_err()
                .contains("budget"));
        }
    }
    let fixed = g0_ir::ScanModel::from_json(&scan_document(&body, "3")).unwrap();
    assert!(fixed.check_shapes(&[vec![1, 2], vec![2, 1, 2]], 9).is_err());
}

// verifies: REQ-DYN-009
#[test]
fn failed_scan_iteration_does_not_commit_carry_and_can_retry() {
    let mut body = Graph::new("gather_cell");
    let h = body
        .input("h", TensorType::new(DType::Float32, [2]))
        .unwrap();
    let x = body
        .input("x", TensorType::new(DType::Float32, []))
        .unwrap();
    let index = body.cast("index", x, DType::Int64).unwrap();
    let sample = body.gather("sample", h, index, 0).unwrap();
    let next = body.add("next", h, x).unwrap();
    body.set_output(next).unwrap();
    body.set_output(sample).unwrap();
    let session = g0_ir::ScanSession::new(
        g0_ir::ScanModel::from_json(&scan_document(&body, "null")).unwrap(),
    )
    .unwrap();
    let carry = tensor(&[2], TensorValue::F32(vec![10., 20.]));
    let invalid = tensor(&[2], TensorValue::F32(vec![1., 9.]));
    assert!(session
        .execute(&[carry.clone(), invalid], 2)
        .unwrap_err()
        .contains("iteration 1"));
    let valid = tensor(&[2], TensorValue::F32(vec![1., 0.]));
    let result = session.execute(&[carry, valid], 2).unwrap();
    assert_eq!(result[0].value, TensorValue::F32(vec![11., 21.]));
    assert_eq!(result[1].value, TensorValue::F32(vec![20., 11.]));
}

// verifies: REQ-DYN-009
// verifies: REQ-ONNX-008
#[test]
fn scan_rejects_mismatched_carry_signature() {
    let mut body = Graph::new("bad");
    body.input("carry", TensorType::new(DType::Float32, [2]))
        .unwrap();
    let element = body
        .input("element", TensorType::new(DType::Float32, [1]))
        .unwrap();
    let sample = body.relu("sample", element).unwrap();
    body.set_output(element).unwrap();
    body.set_output(sample).unwrap();
    let error = g0_ir::ScanModel::from_json(&scan_document(&body, "null")).unwrap_err();
    assert!(error.to_string().contains("carry shape"));
}

fn bind(b: usize, s: usize) -> std::collections::BTreeMap<String, usize> {
    [("B".to_string(), b), ("S".to_string(), s)].into()
}

// verifies: REQ-DYN-019
#[test]
fn pytorch_template_runs_as_runtime_model_like_bound_templates() {
    let template = include_str!("fixtures/pytorch-template.json");
    assert_eq!(json::declared_dimensions(template).unwrap(), ["B", "S"]);
    let model = RuntimeGraph::from_template(template).unwrap();
    assert_eq!(
        RuntimeGraph::from_json(&json::template_to_runtime(template).unwrap())
            .unwrap()
            .graph(),
        model.graph()
    );
    let mut session = RuntimeSession::new(model.clone());
    for (b, s) in [(1, 3), (4, 7), (2, 1), (1, 3), (3, 5)] {
        let bound = json::from_json_with_dimensions(template, &bind(b, s)).unwrap();
        assert_eq!(model.specialize(&[vec![b, s, 8]]).unwrap(), bound);
        let inputs = [floats(&[b, s, 8], b * 7 + s)];
        let actual = session.execute(&inputs).unwrap();
        let expected = static_result(bound, &inputs);
        assert_eq!(actual, expected, "B={b} S={s}");
        assert_eq!(actual[0].shape, [b * s, 8]);
    }
    assert_eq!(session.prepared_plan_count(), 4);
}

// verifies: REQ-DYN-019
#[test]
fn template_conversion_preserves_expressions_ports_and_weights() {
    let mut g = Graph::new("preserve");
    let x = g
        .input("x", TensorType::new(DType::Float32, vec![2, 3, 4]))
        .unwrap();
    let w = g
        .constant_external(
            "w",
            TensorType::new(DType::Float32, vec![4, 4]),
            g0_ir::ExternalTensorData {
                package: "w.girw".into(),
                offset: 64,
                byte_length: 64,
                element_count: 16,
                storage_dtype: g0_ir::WeightStorageDType::Float32,
            },
        )
        .unwrap();
    let target = g
        .constant_i64("target", TensorType::new(DType::Int64, vec![2]), [6, 4])
        .unwrap();
    let y = g.matmul("y", x, w).unwrap();
    let z = g.reshape("z", y, [6, 4]).unwrap();
    g.set_output(z).unwrap();
    g.set_output(target).unwrap();
    g.set_output(y).unwrap();
    let source = json::to_json(&g)
        .replace("[2,3,4]", r#"["B","S",4]"#)
        .replace("[6,4]", r#"["B*S",4]"#);
    let template = format!(r#"{{"dimensions":["B","S"],{}"#, &source[1..]);
    let envelope = json::template_to_runtime(&template).unwrap();
    for expected in [
        r#""runtime_version":1"#,
        r#""dimensions":{"B":{},"S":{}}"#,
        r#""shape":["B*S",4]"#,
        r#""values":["B*S",4]"#,
        r#""package":"w.girw""#,
        r#""offset":64"#,
    ] {
        assert!(envelope.contains(expected), "{expected}: {envelope}");
    }
    let model = RuntimeGraph::from_json(&envelope).unwrap();
    let names = |graph: &Graph, ids: &[g0_ir::ValueId]| {
        ids.iter()
            .map(|id| graph.values[id.0].name.clone().unwrap())
            .collect::<Vec<_>>()
    };
    assert_eq!(names(model.graph(), &model.graph().inputs), ["x"]);
    assert_eq!(
        names(model.graph(), &model.graph().outputs),
        ["z", "target", "y"]
    );
    assert_eq!(
        model.input_shapes().next().unwrap(),
        [
            RuntimeDimension::Expression("B".into()),
            RuntimeDimension::Expression("S".into()),
            RuntimeDimension::Fixed(4)
        ]
    );
    for (b, s) in [(2, 3), (5, 1)] {
        assert_eq!(
            model.specialize(&[vec![b, s, 4]]).unwrap(),
            json::from_json_with_dimensions(&template, &bind(b, s)).unwrap()
        );
    }
    // The template itself still binds with --dim.
    assert!(json::from_json(&template).is_err());
}

// verifies: REQ-DYN-019
#[test]
fn template_symbols_must_occur_directly_in_an_input() {
    let template = include_str!("fixtures/spec/templates/batch_reshape.g0-ir.json");
    // T appears only in a derived shape and attribute.
    let hidden = template
        .replace(r#""dimensions": ["N"]"#, r#""dimensions": ["N", "T"]"#)
        .replace(r#""N*4""#, r#""N*4+T-T""#);
    assert_ne!(hidden, template);
    for error in [
        json::template_to_runtime(&hidden).unwrap_err().to_string(),
        RuntimeGraph::from_template(&hidden)
            .unwrap_err()
            .to_string(),
    ] {
        assert!(error.contains("`T`"), "{error}");
    }
    assert!(RuntimeGraph::from_template(template).is_ok());
    // Runtime envelopes are not templates.
    let envelope = include_str!("fixtures/runtime-attention.json");
    assert!(matches!(
        json::template_to_runtime(envelope),
        Err(json::JsonError::RuntimeModel)
    ));
}
