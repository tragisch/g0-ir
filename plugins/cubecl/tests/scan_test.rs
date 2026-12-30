//! Tanh and forward Scan programs (runtime version 2) on Metal. Tolerance
//! `1e-5 + 1e-5·|ref|`, fixed in docs/plans/cubecl-scan.md before the run.
#![cfg(target_os = "macos")]

use g0_ir::serialization::json;
use g0_ir::{
    DType, EmitOptions, Graph, ReferenceExecutor, RuntimeGraph, RuntimeSession, RuntimeTensor,
    ScanModel, ScanSession, TensorType, TensorValue,
};
use g0_ir_cubecl::{CubeClBackend, CubeClRuntimeSession, CubeClScanSession, CubeClSession};

fn ty(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn tensor(shape: &[usize], data: Vec<f32>) -> RuntimeTensor {
    RuntimeTensor {
        dtype: DType::Float32,
        shape: shape.to_vec(),
        value: TensorValue::F32(data),
    }
}

fn close(actual: &[RuntimeTensor], expected: &[RuntimeTensor]) -> f32 {
    assert_eq!(actual.len(), expected.len());
    let mut worst = 0f32;
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!((&a.dtype, &a.shape), (&e.dtype, &e.shape));
        for (&a, &e) in a
            .value
            .as_f32()
            .unwrap()
            .iter()
            .zip(e.value.as_f32().unwrap())
        {
            if e.is_nan() {
                assert!(a.is_nan(), "{a} != NaN");
                continue;
            }
            let diff = (a - e).abs();
            assert!(diff <= 1e-5 + 1e-5 * e.abs(), "{a} != {e}");
            if e == 0.0 {
                assert_eq!(a.is_sign_negative(), e.is_sign_negative(), "sign of zero");
            }
            worst = worst.max(diff);
        }
    }
    worst
}

fn special_values() -> Vec<f32> {
    let mut values = vec![
        0.0,
        -0.0,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
        1e-30,
        -1e-30,
        8.99,
        9.01,
        -8.99,
        -9.01,
        43.5,
        -43.5,
        f32::MAX,
        f32::MIN,
    ];
    values.extend((0..1009).map(|i| (i as f32 - 504.0) / 50.0));
    values
}

// verifies: REQ-CUBECL-020
#[test]
fn tanh_matches_the_reference_in_concrete_and_runtime_sessions() {
    let values = special_values();
    let n = values.len();
    let mut graph = Graph::new("tanh");
    let x = graph.input("x", ty(&[n])).unwrap();
    let y = graph.tanh("y", x).unwrap();
    graph.set_output(y).unwrap();
    let inputs = [tensor(&[n], values.clone())];
    let reference = ReferenceExecutor::new(graph.clone()).unwrap();
    let expected = reference
        .execute_typed_outputs_positional(&[inputs[0].value.clone()])
        .unwrap();
    let expected = [tensor(&[n], expected[0].as_f32().unwrap().to_vec())];
    let mut session = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
    let concrete = close(&session.execute(&inputs).unwrap(), &expected);
    assert!(session.kernel_variants().contains(&"tanh".to_string()));
    let out = session.execute(&inputs).unwrap();
    let out = out[0].value.as_f32().unwrap();
    assert_eq!(out[2], 1.0);
    assert_eq!(out[3], -1.0);
    assert!(out[4].is_nan());
    // The same operation in a runtime session over a symbolic extent.
    let envelope = format!(
        r#"{{"runtime_version": 1, "dimensions": {{"n": {{"max": 4096}}}}, "graph": {}}}"#,
        json::to_json(&graph).replace(&format!("[{n}]"), "[\"n\"]")
    );
    let model = RuntimeGraph::from_json(&envelope).unwrap();
    let mut runtime = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0).unwrap();
    let mut oracle = RuntimeSession::new(model);
    let mut worst = concrete;
    for take in [n, 7, n] {
        let part = [tensor(&[take], values[..take].to_vec())];
        worst = worst.max(close(
            &runtime.execute(&part).unwrap(),
            &oracle.execute(&part).unwrap(),
        ));
    }
    // The conformance graph that Tanh newly admits runs on Metal as well.
    let corpus = json::from_json(
        &std::fs::read_to_string(fixture("conformance/standalone_activation.g0-ir.json")).unwrap(),
    )
    .unwrap();
    let reference = ReferenceExecutor::new(corpus.clone()).unwrap();
    let mut session = CubeClSession::prepare(&corpus, &EmitOptions::new(), 0).unwrap();
    let inputs: Vec<_> = corpus
        .inputs
        .iter()
        .map(|id| {
            let shape = corpus.values[id.0].tensor.shape.clone();
            let count = shape.iter().product::<usize>();
            tensor(&shape, (0..count).map(|i| (i as f32 - 3.0) * 0.7).collect())
        })
        .collect();
    let values: Vec<_> = inputs.iter().map(|t| t.value.clone()).collect();
    let expected: Vec<_> = reference
        .execute_typed_outputs_positional(&values)
        .unwrap()
        .into_iter()
        .zip(&corpus.outputs)
        .map(|(value, id)| {
            tensor(
                &corpus.values[id.0].tensor.shape,
                value.as_f32().unwrap().to_vec(),
            )
        })
        .collect();
    worst = worst.max(close(&session.execute(&inputs).unwrap(), &expected));
    println!("tanh: {n} values and standalone_activation, max |metal - reference| = {worst:e}");
}

/// A fixture of the core crate, from the Bazel runfiles or the source tree.
fn fixture(name: &str) -> std::path::PathBuf {
    let path = std::path::Path::new("crates/g0-ir/tests/fixtures").join(name);
    if let Some(runfiles) = std::env::var_os("TEST_SRCDIR") {
        std::fs::read_dir(runfiles)
            .unwrap()
            .map(|entry| entry.unwrap().path().join(&path))
            .find(|path| path.is_file())
            .unwrap()
    } else {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(path)
    }
}

const W: [f32; 4] = [0.5, -0.2, 0.1, 0.3];
const R: [f32; 4] = [0.7, 0.1, -0.4, 0.2];
const BIAS: [f32; 2] = [0.1, -0.1];

/// The Custom-RNN cell of `plugins/onnx/scan_example.py`.
fn rnn_cell() -> Graph {
    let mut body = Graph::new("rnn_cell");
    let h = body.input("h", ty(&[1, 2])).unwrap();
    let x = body.input("x", ty(&[1, 2])).unwrap();
    let w = body.constant_f32("W", ty(&[2, 2]), W.to_vec()).unwrap();
    let r = body.constant_f32("R", ty(&[2, 2]), R.to_vec()).unwrap();
    let b = body.constant_f32("b", ty(&[2]), BIAS.to_vec()).unwrap();
    let xw = body.matmul("xw", x, w).unwrap();
    let hr = body.matmul("hr", h, r).unwrap();
    let sum = body.add("sum", xw, hr).unwrap();
    let z = body.add("z", sum, b).unwrap();
    let next = body.tanh("next", z).unwrap();
    let sample = body.mul("sample", next, next).unwrap();
    body.set_output(next).unwrap();
    body.set_output(sample).unwrap();
    body
}

fn program(body: &Graph, length: &str) -> String {
    format!(
        r#"{{"runtime_version":2,"name":"scan","inputs":["initial","sequence"],"outputs":["final","samples"],"length":{length},"body":{}}}"#,
        json::to_json(body)
    )
}

fn sequence(steps: usize) -> RuntimeTensor {
    tensor(
        &[steps, 1, 2],
        (0..steps * 2)
            .map(|i| ((i * 7) % 19) as f32 / 9.0 - 1.0)
            .collect(),
    )
}

// verifies: REQ-CUBECL-019
#[test]
fn scan_session_matches_the_reference_and_checks_before_dispatch() {
    let document = program(&rnn_cell(), r#""steps""#);
    let model = ScanModel::from_json(&document).unwrap();
    let reference = ScanSession::new(model.clone()).unwrap();
    let mut session = CubeClScanSession::new(model, &EmitOptions::new(), 0).unwrap();
    let initial = tensor(&[1, 2], vec![0.2, -0.3]);
    let mut usage = Vec::new();
    let mut worst = 0f32;
    for steps in [0, 1, 13, 1000, 1] {
        let inputs = [initial.clone(), sequence(steps)];
        let before = session.body_stats().dispatches;
        let actual = session.execute(&inputs, 1000).unwrap();
        worst = worst.max(close(&actual, &reference.execute(&inputs, 1000).unwrap()));
        assert_eq!(actual[1].shape, [steps, 1, 2]);
        if steps == 0 {
            assert_eq!(actual[0], initial, "length zero returns the initial carry");
            assert_eq!(session.body_stats().dispatches, before);
        }
        // The caller's carry is not modified.
        assert_eq!(inputs[0], initial);
        usage.push(session.allocator_usage().bytes_in_use);
    }
    assert_eq!(session.body_stats().preparations, 1);
    assert_eq!(session.invocations(), (5, 1015));
    assert_eq!(session.body_stats().invocations, 1015);
    // GPU memory holds the body only; stacked outputs stay on the host.
    assert!(
        usage[1..].iter().all(|&bytes| bytes == usage[1]),
        "{usage:?}"
    );

    // Budget, length and shape errors dispatch nothing and leave the
    // session usable.
    let stats = session.body_stats();
    let error = session
        .execute(&[initial.clone(), sequence(13)], 12)
        .unwrap_err()
        .to_string();
    assert!(error.contains("budget"), "{error}");
    for inputs in [
        vec![tensor(&[2], vec![0.0, 0.0]), sequence(3)],
        vec![initial.clone(), tensor(&[3, 2], vec![0.0; 6])],
        vec![initial.clone()],
        vec![
            initial.clone(),
            RuntimeTensor {
                dtype: DType::Float32,
                shape: vec![2, 1, 2],
                value: TensorValue::F32(vec![0.0; 3]),
            },
        ],
    ] {
        assert!(session.execute(&inputs, 1000).is_err());
    }
    assert_eq!(session.body_stats().dispatches, stats.dispatches);
    assert_eq!(session.body_stats().input_uploads, stats.input_uploads);
    let inputs = [initial.clone(), sequence(13)];
    close(
        &session.execute(&inputs, 13).unwrap(),
        &reference.execute(&inputs, 13).unwrap(),
    );
    // A fixed length is enforced.
    let fixed = ScanModel::from_json(&program(&rnn_cell(), "3")).unwrap();
    let mut fixed = CubeClScanSession::new(fixed, &EmitOptions::new(), 0).unwrap();
    assert!(fixed
        .execute(&[initial.clone(), sequence(4)], 10)
        .unwrap_err()
        .to_string()
        .contains("length"));
    assert_eq!(fixed.body_stats().dispatches, 0);
    println!(
        "Scan: lengths 0, 1, 13, 1000, 1 in one session, max |metal - reference| = {worst:e}, \
         GPU bytes in use {} for every length",
        usage[1]
    );
}

// verifies: REQ-CUBECL-019
#[test]
fn the_plugin_passes_scan_programs_with_supported_bodies() {
    let document = program(&rnn_cell(), "null");
    let output = g0_ir::plugin::serve_with(&CubeClBackend, &[], || Ok(document.clone())).unwrap();
    assert_eq!(output, document);
    // A body outside the profile is rejected before the backend runs.
    let mut body = Graph::new("cell");
    let h = body.input("h", ty(&[2])).unwrap();
    let x = body.input("x", ty(&[2])).unwrap();
    let next = body.add("next", h, x).unwrap();
    let sample = body.exp("sample", next).unwrap();
    body.set_output(next).unwrap();
    body.set_output(sample).unwrap();
    let error =
        g0_ir::plugin::serve_with(&CubeClBackend, &[], || Ok(program(&body, "null"))).unwrap_err();
    assert!(error.contains("Exp"), "{error}");
    assert_eq!(g0_ir_cubecl::capabilities().runtime_versions, vec![1, 2]);
}

/// `plugins/onnx/scan_example.py` imported with `g0-ir import onnx`: its
/// public `Identity` output arrives as `Where(true, next, next)`.
const CUSTOM_RNN: &str = include_str!("fixtures/custom-rnn.json");

// verifies: REQ-CUBECL-019
#[test]
fn imported_onnx_custom_rnn_matches_its_recurrence() {
    let model = ScanModel::from_json(CUSTOM_RNN).unwrap();
    assert_eq!(model.input_names(), &["H0".to_string(), "X".to_string()]);
    let reference = ScanSession::new(model.clone()).unwrap();
    let mut session = CubeClScanSession::new(model, &EmitOptions::new(), 0).unwrap();
    let output = g0_ir::plugin::serve_with(&CubeClBackend, &[], || Ok(CUSTOM_RNN.into())).unwrap();
    assert_eq!(output, CUSTOM_RNN);
    let initial = tensor(&[1, 2], vec![0.2, -0.3]);
    let mut worst = 0f32;
    for steps in [0, 1, 13, 1000] {
        let inputs = [initial.clone(), sequence(steps)];
        let actual = session.execute(&inputs, 1000).unwrap();
        worst = worst.max(close(&actual, &reference.execute(&inputs, 1000).unwrap()));
        // The independent recurrence of scan_example.py.
        let mut h = [0.2f32, -0.3];
        let x = inputs[1].value.as_f32().unwrap();
        for (step, element) in x.as_chunks::<2>().0.iter().enumerate() {
            let next: Vec<f32> = (0..2)
                .map(|j| {
                    (element[0] * W[j]
                        + element[1] * W[2 + j]
                        + h[0] * R[j]
                        + h[1] * R[2 + j]
                        + BIAS[j])
                        .tanh()
                })
                .collect();
            h = [next[0], next[1]];
            let y = &actual[1].value.as_f32().unwrap()[step * 2..step * 2 + 2];
            for (a, e) in y.iter().zip(h) {
                assert!(
                    (a - e).abs() <= 1e-5 + 1e-5 * e.abs(),
                    "step {step}: {a} != {e}"
                );
            }
        }
        for (a, e) in actual[0].value.as_f32().unwrap().iter().zip(h) {
            assert!((a - e).abs() <= 1e-5 + 1e-5 * e.abs(), "{a} != {e}");
        }
    }
    println!("ONNX Custom-RNN: lengths 0, 1, 13, 1000, max |metal - reference| = {worst:e}");
}

// clarifies: REQ-CUBECL-019
#[test]
fn only_constant_identity_selections_are_admitted() {
    let build = |same: bool, constant: bool| {
        let mut graph = Graph::new("select");
        let x = graph.input("x", ty(&[3])).unwrap();
        let y = graph.input("y", ty(&[3])).unwrap();
        let condition = if constant {
            graph
                .constant_bool(
                    "c",
                    TensorType::new(DType::Bool, Vec::<usize>::new()),
                    [false],
                )
                .unwrap()
        } else {
            graph
                .input("c", TensorType::new(DType::Bool, Vec::<usize>::new()))
                .unwrap()
        };
        let other = if same { x } else { y };
        let out = graph.where_select("out", condition, x, other).unwrap();
        let sum = graph.add("sum", out, y).unwrap();
        graph.set_output(out).unwrap();
        graph.set_output(sum).unwrap();
        graph
    };
    let graph = build(true, true);
    let mut session = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
    let inputs = [
        tensor(&[3], vec![1.0, -0.0, f32::NAN]),
        tensor(&[3], vec![2.0; 3]),
    ];
    let out = session.execute(&inputs).unwrap();
    let copied = out[0].value.as_f32().unwrap();
    assert_eq!(copied[..2], [1.0, -0.0]);
    assert!(copied[1].is_sign_negative() && copied[2].is_nan());
    for (same, constant) in [(false, true), (true, false)] {
        let error = CubeClSession::prepare(&build(same, constant), &EmitOptions::new(), 0)
            .err()
            .expect("rejected")
            .to_string();
        assert!(error.contains("Where") || error.contains("bool"), "{error}");
    }
}
