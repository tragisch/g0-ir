#![cfg(target_os = "macos")]

use g0_ir::weights::{FileWeightResolver, WeightPackageBuilder};
use g0_ir::{
    BackendError, DType, EmitOptions, Graph, ReferenceExecutor, RuntimeTensor, TensorType,
    TensorValue, ValueId, WeightStorageDType,
};
use g0_ir_cubecl::{prepare_graph, CubeClRuntimeSession, CubeClSession};

fn ty(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn input(shape: &[usize], data: Vec<f32>) -> RuntimeTensor {
    RuntimeTensor {
        dtype: DType::Float32,
        shape: shape.to_vec(),
        value: TensorValue::F32(data),
    }
}

fn data(n: usize, seed: usize) -> Vec<f32> {
    (0..n)
        .map(|i| ((i * 13 + seed) % 31) as f32 / 13.0 - 1.0)
        .collect()
}

fn compare(
    graph: &Graph,
    inputs: &[RuntimeTensor],
    actual: &[RuntimeTensor],
    reference: &ReferenceExecutor,
) {
    let values: Vec<_> = inputs.iter().map(|t| t.value.clone()).collect();
    let expected = reference.execute_typed_outputs_positional(&values).unwrap();
    assert_eq!(actual.len(), expected.len());
    for ((a, e), &id) in actual.iter().zip(expected).zip(&graph.outputs) {
        assert_eq!(a.dtype, DType::Float32);
        assert_eq!(a.shape, graph.values[id.0].tensor.shape);
        let a = a.value.as_f32().unwrap();
        let e = e.as_f32().unwrap();
        assert_eq!(a.len(), e.len());
        for (&a, &e) in a.iter().zip(e) {
            assert!((a - e).abs() <= 1e-4 + 1e-4 * e.abs(), "{a} != {e}");
        }
    }
}

fn model() -> Graph {
    let mut g = Graph::new("fanout");
    let x = g.input("x", ty(&[5, 13])).unwrap();
    let bias = g.input("bias", ty(&[7])).unwrap();
    let w = g.constant_f32("w", ty(&[13, 7]), data(91, 3)).unwrap();
    let factor = g.constant_f32("factor", ty(&[]), vec![0.31]).unwrap();
    let mm = g.matmul("mm", x, w).unwrap();
    let added = g.add("added", mm, bias).unwrap();
    let scaled = g.mul("scaled", mm, factor).unwrap();
    let relu = g.relu("relu", added).unwrap();
    let out = g.add("out", scaled, relu).unwrap();
    for v in [out, mm, bias, factor] {
        g.set_output(v).unwrap();
    }
    g
}

// verifies: REQ-CUBECL-003
// verifies: REQ-CUBECL-005
#[test]
fn graph_translation_and_persistent_buffers_across_one_thousand_calls() {
    let g = model();
    let mut s = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let r = ReferenceExecutor::new(g.clone()).unwrap();
    let before = s.stats();
    let plan = s.plan().memory_plan();
    assert_eq!(before.preparations, 1);
    assert_eq!(before.constant_uploads, 2);
    assert_eq!(before.constant_upload_bytes, 92 * 4);
    assert_eq!(before.logical_buffers, plan.slots.len() + 4);
    assert!(plan.slots.len() < 5);
    let mut warm_usage = None;
    for i in 0..1000 {
        let x = if i % 3 == 0 {
            vec![0.; 65]
        } else {
            data(65, i % 7)
        };
        let inputs = [input(&[5, 13], x), input(&[7], data(7, i % 11))];
        let result = s.execute(&inputs).unwrap();
        compare(&g, &inputs, &result, &r);
        if i == 19 {
            warm_usage = Some(s.allocator_usage());
        }
    }
    let warm_usage = warm_usage.unwrap();
    let final_usage = s.allocator_usage();
    println!("allocator warm={warm_usage:?} final={final_usage:?}");
    assert_eq!(warm_usage.number_allocs, final_usage.number_allocs);
    assert_eq!(warm_usage.bytes_in_use, final_usage.bytes_in_use);
    assert_eq!(warm_usage.bytes_reserved, final_usage.bytes_reserved);
    let after = s.stats();
    assert_eq!(after.invocations, 1000);
    assert_eq!(after.preparations, before.preparations);
    assert_eq!(after.logical_buffers, before.logical_buffers);
    assert_eq!(after.logical_bytes, before.logical_bytes);
    assert_eq!(after.constant_uploads, before.constant_uploads);
    assert_eq!(after.constant_upload_bytes, before.constant_upload_bytes);
    assert_eq!(after.dispatches, 5000);
    assert_eq!(after.input_uploads, 2000);
    assert_eq!(after.output_reads, 4000);
    println!(
        "device={}, before={before:?}, after={after:?}",
        s.device_name()
    );
    // Rejected input must leave the session and its counters usable.
    assert!(s
        .execute(&[input(&[5, 13], vec![0.; 64]), input(&[7], data(7, 1))])
        .is_err());
    assert_eq!(s.stats(), after);
    let inputs = [input(&[5, 13], data(65, 7)), input(&[7], data(7, 4))];
    compare(&g, &inputs, &s.execute(&inputs).unwrap(), &r);
    // A second session owns its own logical resources.
    let mut other =
        CubeClSession::prepare(&g, &EmitOptions::new().with_no_optimize(true), 0).unwrap();
    assert_eq!(other.stats(), before);
    compare(&g, &inputs, &other.execute(&inputs).unwrap(), &r);
    let both = s.allocator_usage();
    drop(other);
    let remaining = s.allocator_usage();
    println!("allocator two sessions={both:?} remaining={remaining:?}");
    assert!(remaining.bytes_in_use < both.bytes_in_use);
}

// verifies: REQ-CUBECL-003
// verifies: REQ-CUBECL-007
#[test]
fn scalar_and_two_dimensional_broadcast_with_odd_tail() {
    let mut g = Graph::new("broadcast");
    let x = g.input("x", ty(&[3, 43])).unwrap();
    let row = g.input("row", ty(&[43])).unwrap();
    let col = g.input("col", ty(&[3, 1])).unwrap();
    let scalar = g.input("scalar", ty(&[])).unwrap();
    let a = g.add("a", row, col).unwrap();
    let b = g.mul("b", scalar, a).unwrap();
    let c = g.add("c", x, b).unwrap();
    let y = g.relu("y", c).unwrap();
    g.set_output(y).unwrap();
    let inputs = [
        input(&[3, 43], data(129, 2)),
        input(&[43], data(43, 3)),
        input(&[3, 1], data(3, 5)),
        input(&[], vec![0.4]),
    ];
    let r = ReferenceExecutor::new(g.clone()).unwrap();
    let mut s = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    compare(&g, &inputs, &s.execute(&inputs).unwrap(), &r);
}

// verifies: REQ-CUBECL-004
// verifies: REQ-CUBECL-005
#[test]
fn external_weights_are_resolved_once_and_invalid_packages_are_rejected() {
    let directory = std::env::temp_dir().join(format!("g0-cubecl-weights-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    struct Cleanup(std::path::PathBuf);
    impl Drop for Cleanup {
        fn drop(&mut self) {
            let _ = std::fs::remove_dir_all(&self.0);
        }
    }
    let _cleanup = Cleanup(directory.clone());
    let path = directory.join("w.girw");
    let data = data(35, 2);
    let bytes: Vec<_> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
    let mut builder = WeightPackageBuilder::new();
    builder
        .add("w", WeightStorageDType::Float32, 35, bytes.clone())
        .unwrap();
    let references = builder.write_to(&path).unwrap();
    let mut g = Graph::new("external");
    let x = g.input("x", ty(&[3, 5])).unwrap();
    let w = g
        .constant_external("w", ty(&[5, 7]), references[0].clone())
        .unwrap();
    let y = g.matmul("y", x, w).unwrap();
    g.set_output(y).unwrap();
    g.set_output(w).unwrap();
    for invalid_offset in [true, false] {
        let mut bad = g.clone();
        let mut reference = references[0].clone();
        if invalid_offset {
            reference.offset += 4;
        } else {
            reference.byte_length -= 4;
        }
        bad.values[w.0].data = Some(g0_ir::TensorData::External(reference));
        assert!(CubeClSession::prepare(
            &bad,
            &EmitOptions::new().with_weights_dir(directory.clone()),
            0
        )
        .is_err());
    }
    let mut inline = g.clone();
    inline.values[w.0].data = Some(g0_ir::TensorData::Float32(data));
    let opts = EmitOptions::new().with_weights_dir(directory.clone());
    let r = ReferenceExecutor::new_with_resolver(g.clone(), FileWeightResolver::new(&directory))
        .unwrap();
    let inputs = [input(&[3, 5], vec![0.2; 15])];
    let mut session = CubeClSession::prepare(&g, &opts, 0).unwrap();
    let outputs = session.execute(&inputs).unwrap();
    compare(&g, &inputs, &outputs, &r);
    let actual_bytes: Vec<_> = outputs[1]
        .value
        .as_f32()
        .unwrap()
        .iter()
        .flat_map(|v| v.to_le_bytes())
        .collect();
    assert_eq!(actual_bytes, bytes);
    let mut inline_session = CubeClSession::prepare(&inline, &EmitOptions::new(), 0).unwrap();
    assert_eq!(outputs, inline_session.execute(&inputs).unwrap());
    // Corrupt the on-disk weight after preparation: an existing session
    // must continue to use exactly the uploaded bytes.
    let mut corrupted = std::fs::read(&path).unwrap();
    corrupted[references[0].offset as usize] ^= 0x80;
    std::fs::write(&path, corrupted).unwrap();
    assert!(CubeClSession::prepare(&g, &opts, 0).is_err());
    assert_eq!(session.execute(&inputs).unwrap(), outputs);
    assert_eq!(session.stats().constant_uploads, 1);
    std::fs::remove_file(&path).unwrap();
    assert!(CubeClSession::prepare(&g, &opts, 0).is_err());
    assert!(CubeClSession::prepare(&g, &EmitOptions::new(), 0).is_err());
}

// verifies: REQ-CUBECL-002
#[test]
fn rejects_unsupported_shapes_and_layouts() {
    for tensor in [
        ty(&[1, 2, 3, 4, 5]),
        ty(&[0, 2]),
        ty(&[2]).with_layout("N"),
        ty(&[u32::MAX as usize]),
    ] {
        let mut g = Graph::new("shape");
        let x = g.input("x", tensor).unwrap();
        g.set_output(x).unwrap();
        assert!(prepare_graph(&g, true).is_err());
    }
}

// verifies: REQ-CUBECL-005
#[test]
fn smaller_output_reuses_larger_slot_without_reading_capacity() {
    let mut g = Graph::new("slot_views");
    let x = g.input("x", ty(&[3, 5])).unwrap();
    let w1 = g.constant_f32("w1", ty(&[5, 43]), data(215, 1)).unwrap();
    let w2 = g.constant_f32("w2", ty(&[43, 7]), data(301, 2)).unwrap();
    let w3 = g.constant_f32("w3", ty(&[7, 2]), data(14, 3)).unwrap();
    let a = g.matmul("a", x, w1).unwrap();
    let b = g.matmul("b", a, w2).unwrap();
    let c = g.matmul("c", b, w3).unwrap();
    g.set_output(c).unwrap();
    let opts = EmitOptions::new().with_no_optimize(true);
    let mut s = CubeClSession::prepare(&g, &opts, 0).unwrap();
    let plan = s.plan().memory_plan();
    assert_eq!(plan.tensors[a.0].slot, plan.tensors[c.0].slot);
    assert_eq!(plan.slots[plan.tensors[c.0].slot.unwrap()], 129 * 4);
    let r = ReferenceExecutor::new(g.clone()).unwrap();
    let inputs = [input(&[3, 5], data(15, 9))];
    compare(&g, &inputs, &s.execute(&inputs).unwrap(), &r);
    assert_eq!(s.stats().output_read_bytes, 6 * 4);
}

// verifies: REQ-CUBECL-002
#[test]
fn state_is_rejected_before_device_preparation() {
    let mut g = Graph::new("state");
    let x = g.input("x", ty(&[3])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    g.add_state(x, y).unwrap();
    assert!(prepare_graph(&g, false).is_err());
}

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

fn temp_folder(name: &str) -> std::path::PathBuf {
    let path = std::env::temp_dir().join(format!("g0-cubecl-{name}-{}", std::process::id()));
    std::fs::create_dir_all(&path).unwrap();
    path
}

fn runner() -> std::path::PathBuf {
    if let Some(runfiles) = std::env::var_os("TEST_SRCDIR") {
        std::path::PathBuf::from(runfiles).join("_main/g0-ir-cubecl-run")
    } else {
        // Only Cargo sets this at compile time; Bazel takes the branch above.
        let path = option_env!("CARGO_BIN_EXE_g0-ir-cubecl-run");
        path.expect("Cargo provides the runner path").into()
    }
}

fn run_cli(
    graph: &Graph,
    folder: &std::path::Path,
    invocations: &[Vec<RuntimeTensor>],
) -> Vec<Vec<RuntimeTensor>> {
    let prepared = folder.join("prepared");
    let args = [
        "--weights".into(),
        folder.display().to_string(),
        "--out".into(),
        prepared.display().to_string(),
        "--".into(),
        "--bundle".into(),
    ];
    g0_ir::plugin::serve_with(&g0_ir_cubecl::CubeClBackend, &args, || {
        Ok(g0_ir::serialization::json::to_json(graph))
    })
    .unwrap();
    let document: Vec<_> = invocations
        .iter()
        .map(|inputs| {
            inputs.iter().map(|t|
        serde_json::json!({"dtype":"float32","shape":t.shape,"data":t.value.as_f32().unwrap()})
    ).collect::<Vec<_>>()
        })
        .collect();
    let path = folder.join("inputs.json");
    std::fs::write(&path, serde_json::to_vec(&document).unwrap()).unwrap();
    let result = std::process::Command::new(runner())
        .arg(prepared.join("graph.json"))
        .arg("--weights")
        .arg(folder)
        .arg("--inputs")
        .arg(&path)
        .output()
        .unwrap();
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let output: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    output
        .as_array()
        .unwrap()
        .iter()
        .map(|call| {
            call.as_array()
                .unwrap()
                .iter()
                .map(|tensor| {
                    assert_eq!(tensor["dtype"], "float32");
                    input(
                        &serde_json::from_value::<Vec<usize>>(tensor["shape"].clone()).unwrap(),
                        serde_json::from_value(tensor["data"].clone()).unwrap(),
                    )
                })
                .collect()
        })
        .collect()
}

// verifies: REQ-CUBECL-003
// verifies: REQ-CUBECL-004
// verifies: REQ-CUBECL-005
// verifies: REQ-CUBECL-008
#[test]
fn multilayer_mlp_inline_and_external_on_metal_and_runner() {
    for batch in [1, 9, 37] {
        let folder = temp_folder(&format!("mlp-{batch}"));
        let mut graph = Graph::new("mlp");
        let x = graph.input("x", ty(&[batch, 13])).unwrap();
        let mut builder = WeightPackageBuilder::new();
        let specs = [
            ("w1", vec![13, 17]),
            ("b1", vec![17]),
            ("w2", vec![17, 7]),
            ("b2", vec![7]),
        ];
        let mut inline = Vec::new();
        for (i, (name, shape)) in specs.iter().enumerate() {
            let values = data(shape.iter().product(), i + 2);
            builder
                .add(
                    *name,
                    WeightStorageDType::Float32,
                    values.len(),
                    values
                        .iter()
                        .flat_map(|x| x.to_le_bytes())
                        .collect::<Vec<_>>(),
                )
                .unwrap();
            inline.push(graph.constant_f32(*name, ty(shape), values).unwrap());
        }
        let a = graph.matmul("matmul1", x, inline[0]).unwrap();
        let b = graph.add("bias1", a, inline[1]).unwrap();
        let h = graph.relu("hidden", b).unwrap();
        let a2 = graph.matmul("matmul2", h, inline[2]).unwrap();
        let b2 = graph.add("bias2", a2, inline[3]).unwrap();
        let y = graph.relu("output", b2).unwrap();
        graph.set_output(y).unwrap();
        graph.set_output(h).unwrap();
        let reference = ReferenceExecutor::new(graph.clone()).unwrap();
        let mut external = graph.clone();
        let references = builder.write_to(folder.join("mlp.girw")).unwrap();
        for (id, reference) in inline.iter().zip(references) {
            external.values[id.0].data = Some(g0_ir::TensorData::External(reference));
        }
        let options = EmitOptions::new().with_weights_dir(&folder);
        let mut session = CubeClSession::prepare(&external, &options, 0).unwrap();
        let mut inline_session = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
        let invocations = vec![
            vec![input(&[batch, 13], data(batch * 13, 1))],
            vec![input(&[batch, 13], data(batch * 13, 8))],
        ];
        for inputs in &invocations {
            let actual = session.execute(inputs).unwrap();
            compare(&graph, inputs, &actual, &reference);
            assert_eq!(actual, inline_session.execute(inputs).unwrap());
        }
        assert_eq!(session.stats().constant_uploads, 4);
        assert_eq!(session.stats().dispatches, 4);
        assert_eq!(session.stats().output_reads, 4);
        assert_eq!(session.stats().output_read_bytes, 2 * batch * (7 + 17) * 4);
        for (inputs, actual) in invocations
            .iter()
            .zip(run_cli(&external, &folder, &invocations))
        {
            compare(&graph, inputs, &actual, &reference);
        }
        println!("mlp batch={batch} {:?}", session.stats());
        std::fs::remove_dir_all(folder).unwrap();
    }
}

// verifies: REQ-CUBECL-002
// verifies: REQ-CUBECL-003
// verifies: REQ-CUBECL-007
// verifies: REQ-CUBECL-008
#[test]
fn specialized_onnx_attention_matches_ort_and_reference_on_metal_and_runner() {
    let runtime = g0_ir::RuntimeGraph::from_json(
        &std::fs::read_to_string(fixture("runtime-attention.json")).unwrap(),
    )
    .unwrap();
    let expected = std::fs::read_to_string(fixture("runtime-attention-ort.txt")).unwrap();
    let mut max_error = 0.0f32;
    for (i, ((b, s), reference)) in [(1usize, 3usize), (4, 7), (2, 1), (1, 3)]
        .into_iter()
        .zip(expected.lines())
        .enumerate()
    {
        let shape = vec![b, s, 4];
        let graph = runtime.specialize(&[shape.clone(), shape.clone()]).unwrap();
        let reference_executor = ReferenceExecutor::new(graph.clone()).unwrap();
        let mut session = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
        let x = input(
            &shape,
            (0..b * s * 4).map(|i| i as f32 / 10.0 - 1.0).collect(),
        );
        let inputs = vec![x.clone(), x];
        let actual = session.execute(&inputs).unwrap();
        compare(&graph, &inputs, &actual, &reference_executor);
        let expected: Vec<f32> = reference
            .split_whitespace()
            .map(|x| x.parse().unwrap())
            .collect();
        let values = actual[0].value.as_f32().unwrap();
        assert_eq!(values.len(), expected.len());
        for (&a, &e) in values.iter().zip(&expected) {
            let err = (a - e).abs();
            assert!(err <= 1e-5 + 1e-5 * e.abs(), "{a} != {e}");
            max_error = max_error.max(err);
        }
        let changed = input(&shape, data(b * s * 4, 5));
        let other = vec![changed.clone(), changed];
        compare(
            &graph,
            &other,
            &session.execute(&other).unwrap(),
            &reference_executor,
        );
        assert_eq!(session.stats().output_reads, 2);
        assert_eq!(session.stats().output_read_bytes, 2 * b * s * 4 * 4);
        assert_eq!(session.stats().constant_uploads, 1);
        let folder = temp_folder(&format!("attention-{i}"));
        let invocations = vec![inputs, other];
        for (inputs, actual) in invocations
            .iter()
            .zip(run_cli(&graph, &folder, &invocations))
        {
            compare(&graph, inputs, &actual, &reference_executor);
        }
        println!("attention B={b} S={s} {:?}", session.stats());
        std::fs::remove_dir_all(folder).unwrap();
    }
    println!("maximum ONNX Runtime absolute error={max_error}");
}

// verifies: REQ-CUBECL-003
// verifies: REQ-CUBECL-007
#[test]
fn transpose_reshape_reductions_and_batch_broadcast() {
    let mut g = Graph::new("rank4");
    let x = g.input("x", ty(&[2, 3, 4, 5])).unwrap();
    let t = g.transpose("t", x, [3, 1, 0, 2]).unwrap();
    let r = g.reshape("r", t, [5, 24]).unwrap();
    let sum = g.reduce_sum("sum", t, [-1, 1], false).unwrap();
    let mean = g.reduce_mean("mean", t, [0, 2], true).unwrap();
    let sm = g.softmax("sm", r).unwrap();
    for y in [t, r, sum, mean, sm] {
        g.set_output(y).unwrap();
    }
    let x = input(&[2, 3, 4, 5], data(120, 7));
    let r = ReferenceExecutor::new(g.clone()).unwrap();
    let mut s = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    compare(
        &g,
        std::slice::from_ref(&x),
        &s.execute(std::slice::from_ref(&x)).unwrap(),
        &r,
    );

    for (left, right) in [([1, 3, 5], [2, 5, 7]), ([2, 3, 5], [1, 5, 7])] {
        let mut g = Graph::new("batch_broadcast");
        let a = g.input("a", ty(&left)).unwrap();
        let b = g.input("b", ty(&right)).unwrap();
        let y = g.matmul("y", a, b).unwrap();
        g.set_output(y).unwrap();
        let inputs = [
            input(&left, data(left.iter().product(), 2)),
            input(&right, data(right.iter().product(), 3)),
        ];
        let r = ReferenceExecutor::new(g.clone()).unwrap();
        let mut s = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
        compare(&g, &inputs, &s.execute(&inputs).unwrap(), &r);
    }
}

// verifies: REQ-CUBECL-007
#[test]
fn normalization_and_reductions_preserve_reference_special_values() {
    let mut g = Graph::new("special_values");
    let x = g.input("x", ty(&[4, 3])).unwrap();
    let softmax = g.softmax("softmax", x).unwrap();
    let sum = g.reduce_sum("sum", x, [1], false).unwrap();
    let mean = g.reduce_mean("mean", x, [1], true).unwrap();
    for y in [softmax, sum, mean] {
        g.set_output(y).unwrap();
    }
    let inputs = [input(
        &[4, 3],
        vec![
            1000.,
            999.,
            -1000.,
            f32::NAN,
            0.,
            1.,
            f32::INFINITY,
            2.,
            -1.,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
            f32::NEG_INFINITY,
        ],
    )];
    let expected = ReferenceExecutor::new(g.clone())
        .unwrap()
        .execute_typed_outputs_positional(&[inputs[0].value.clone()])
        .unwrap();
    let mut session = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let actual = session.execute(&inputs).unwrap();
    for (a, e) in actual.iter().zip(expected) {
        for (&a, &e) in a.value.as_f32().unwrap().iter().zip(e.as_f32().unwrap()) {
            assert!(
                if e.is_nan() {
                    a.is_nan()
                } else if e.is_infinite() {
                    a == e
                } else {
                    (a - e).abs() <= 1e-4 + 1e-4 * e.abs()
                },
                "{a} != {e}"
            );
        }
    }
}

// verifies: REQ-CUBECL-010
#[test]
fn rank_four_matmul_matches_reference_for_every_batch_layout() {
    // (left batch axes, right batch axes); an empty list is a rank-2 operand.
    let batches: [(&[usize], &[usize]); 15] = [
        (&[2, 3], &[2, 3]),
        (&[1, 3], &[2, 3]),
        (&[2, 1], &[2, 3]),
        (&[2, 3], &[1, 3]),
        (&[2, 3], &[2, 1]),
        (&[1, 1], &[2, 3]),
        (&[2, 3], &[1, 1]),
        (&[2, 1], &[1, 3]),
        (&[1, 3], &[2, 1]),
        (&[2, 3], &[]),
        (&[], &[2, 3]),
        (&[2, 3], &[3]),
        (&[3], &[2, 3]),
        (&[2, 1], &[3]),
        (&[1], &[2, 3]),
    ];
    for (left, right) in batches {
        for (m, k, n) in [(9, 5, 7), (1, 13, 3)] {
            let left = [left, &[m, k]].concat();
            let right = [right, &[k, n]].concat();
            let mut g = Graph::new("rank4_matmul");
            let a = g.input("a", ty(&left)).unwrap();
            let b = g.input("b", ty(&right)).unwrap();
            let y = g.matmul("y", a, b).unwrap();
            g.set_output(y).unwrap();
            let reference = ReferenceExecutor::new(g.clone()).unwrap();
            for no_optimize in [false, true] {
                let options = EmitOptions::new().with_no_optimize(no_optimize);
                for rows in [None, Some(1), Some(4), Some(8)] {
                    let mut session =
                        CubeClSession::prepare_with_rows(&g, &options, 0, rows).unwrap();
                    for seed in [2, 8] {
                        let inputs = [
                            input(&left, data(left.iter().product(), seed)),
                            input(&right, data(right.iter().product(), seed + 1)),
                        ];
                        let output = session.execute(&inputs).unwrap();
                        compare(&g, &inputs, &output, &reference);
                    }
                    assert_eq!(session.stats().dispatches, 2);
                }
            }
        }
    }
}

// verifies: REQ-CUBECL-006
// verifies: REQ-CUBECL-010
#[test]
fn rank_four_dense_layer_is_fused_like_lower_ranks() {
    let (left, right, bias) = ([2, 1, 9, 5], [3, 5, 7], [7]);
    let mut g = Graph::new("rank4_fusion");
    let x = g.input("x", ty(&left)).unwrap();
    let w = g.constant_f32("w", ty(&right), data(105, 3)).unwrap();
    let b = g.constant_f32("b", ty(&bias), data(7, 5)).unwrap();
    let mm = g.matmul("mm", x, w).unwrap();
    let a = g.add("add", mm, b).unwrap();
    let y = g.relu("relu", a).unwrap();
    g.set_output(y).unwrap();
    let reference = ReferenceExecutor::new(g.clone()).unwrap();
    let inputs = [input(&left, data(90, 7))];
    for (no_optimize, dispatches) in [(false, 1), (true, 3)] {
        for rows in [1, 4, 8] {
            let options = EmitOptions::new().with_no_optimize(no_optimize);
            let mut session =
                CubeClSession::prepare_with_rows(&g, &options, 0, Some(rows)).unwrap();
            let output = session.execute(&inputs).unwrap();
            compare(&g, &inputs, &output, &reference);
            assert_eq!(session.stats().dispatches, dispatches);
        }
    }
}

// verifies: REQ-CUBECL-010
#[test]
fn incompatible_matmul_batch_axes_are_rejected() {
    for shape in [[3, 3, 4, 5], [2, 2, 4, 5]] {
        let mut g = Graph::new("bad_batch");
        let a = g.input("a", ty(&[2, 3, 4, 5])).unwrap();
        let b = g.input("b", ty(&[2, 3, 5, 7])).unwrap();
        let y = g.matmul("y", a, b).unwrap();
        g.set_output(y).unwrap();
        g.values[a.0].tensor.shape = shape.to_vec();
        for no_optimize in [false, true] {
            assert!(prepare_graph(&g, no_optimize).is_err());
        }
    }
}

/// Execute `a / b` on Metal and pair every result with the reference result.
fn divide(left: (&[usize], Vec<f32>), right: (&[usize], Vec<f32>)) -> Vec<(f32, f32)> {
    let mut g = Graph::new("div");
    let a = g.input("a", ty(left.0)).unwrap();
    let b = g.input("b", ty(right.0)).unwrap();
    let y = g.div("y", a, b).unwrap();
    g.set_output(y).unwrap();
    let inputs = [input(left.0, left.1), input(right.0, right.1)];
    let expected = ReferenceExecutor::new(g.clone())
        .unwrap()
        .execute_typed_outputs_positional(
            &inputs.iter().map(|t| t.value.clone()).collect::<Vec<_>>(),
        )
        .unwrap();
    let mut session = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let actual = session.execute(&inputs).unwrap();
    assert_eq!(actual[0].shape, g.values[y.0].tensor.shape);
    let (actual, expected) = (
        actual[0].value.as_f32().unwrap(),
        expected[0].as_f32().unwrap(),
    );
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .copied()
        .zip(expected.iter().copied())
        .collect()
}

// Metal may round a quotient differently from the host by a few units.
fn close_quotient(a: f32, e: f32) -> bool {
    (a - e).abs() <= 4.0 * f32::EPSILON * e.abs()
}

// verifies: REQ-CUBECL-011
#[test]
fn division_matches_reference_with_broadcasting_on_both_operands() {
    let shapes: [(&[usize], &[usize]); 9] = [
        (&[3, 43], &[3, 43]),
        (&[3, 43], &[]),
        (&[], &[3, 43]),
        (&[], &[]),
        (&[3, 43], &[43]),
        (&[3, 1], &[1, 43]),
        (&[2, 1, 4, 1], &[3, 1, 5]),
        (&[5], &[2, 3, 4, 5]),
        (&[2, 3, 4, 5], &[2, 1, 4, 1]),
    ];
    for (left, right) in shapes {
        let numerator = data(left.iter().product(), 2);
        let divisor = data(right.iter().product(), 5)
            .into_iter()
            .map(|v| v + 0.04)
            .collect();
        for (a, e) in divide((left, numerator), (right, divisor)) {
            assert!(close_quotient(a, e), "{left:?} / {right:?}: {a} != {e}");
        }
    }
}

// verifies: REQ-CUBECL-011
#[test]
fn division_preserves_reference_special_values() {
    let special = [
        0.0,
        -0.0,
        1.0,
        -3.0,
        f32::MIN_POSITIVE,
        -f32::MIN_POSITIVE,
        1e-30,
        1e30,
        f32::MAX,
        -f32::MAX,
        f32::INFINITY,
        f32::NEG_INFINITY,
        f32::NAN,
    ];
    let n = special.len();
    let pairs = divide((&[n, 1], special.to_vec()), (&[1, n], special.to_vec()));
    let mut wrong = Vec::new();
    for (i, (a, e)) in pairs.into_iter().enumerate() {
        let equal = if e.is_nan() {
            a.is_nan()
        } else if e.is_subnormal() {
            // Metal flushes subnormal results; the sign survives.
            a.to_bits() == 0.0f32.copysign(e).to_bits()
        } else if e == 0.0 || e.is_infinite() {
            a.to_bits() == e.to_bits()
        } else {
            close_quotient(a, e)
        };
        if !equal {
            wrong.push(format!(
                "{:e} / {:e}: {a:e} != {e:e}",
                special[i / n],
                special[i % n]
            ));
        }
    }
    assert!(wrong.is_empty(), "{}", wrong.join("\n"));
}

// Metal reads subnormal operands as zero. This pins the documented difference
// from the reference, which divides them exactly.
// verifies: REQ-CUBECL-011
#[test]
fn division_treats_subnormal_operands_as_zero() {
    let tiny = 1e-39f32;
    assert!(tiny.is_subnormal());
    let left = vec![tiny, -tiny, 1e-10, 1e-10, tiny];
    let right = vec![1.0, 1.0, tiny, -tiny, tiny];
    let actual: Vec<_> = divide((&[5], left), (&[5], right))
        .into_iter()
        .map(|(a, _)| a)
        .collect();
    let flushed = [0.0, -0.0, f32::INFINITY, f32::NEG_INFINITY];
    for (a, e) in actual.iter().zip(flushed) {
        assert_eq!(a.to_bits(), e.to_bits());
    }
    assert!(actual[4].is_nan());
}

// verifies: REQ-CUBECL-011
#[test]
fn division_after_matmul_is_not_fused_as_addition() {
    let mut g = Graph::new("no_fusion");
    let x = g.input("x", ty(&[3, 5])).unwrap();
    let w = g.constant_f32("w", ty(&[5, 7]), data(35, 3)).unwrap();
    let d = g.constant_f32("d", ty(&[7]), vec![2.5; 7]).unwrap();
    let mm = g.matmul("mm", x, w).unwrap();
    let q = g.div("q", mm, d).unwrap();
    let y = g.relu("y", q).unwrap();
    g.set_output(y).unwrap();
    let inputs = [input(&[3, 5], data(15, 7))];
    let reference = ReferenceExecutor::new(g.clone()).unwrap();
    let mut session = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let output = session.execute(&inputs).unwrap();
    compare(&g, &inputs, &output, &reference);
    assert_eq!(session.stats().dispatches, 3);
}

/// Normalize on Metal with `operands` of scale and bias (0, 1 or 2) and pair
/// every result with the reference result. No epsilon means the default.
fn normalize(
    shape: &[usize],
    normalized: &[usize],
    values: Vec<f32>,
    operands: usize,
    epsilon: Option<f64>,
) -> Vec<(f32, f32)> {
    let width: usize = normalized.iter().product();
    let mut g = Graph::new("layer_norm");
    let x = g.input("x", ty(shape)).unwrap();
    let scale = (operands > 0).then(|| g.input("scale", ty(normalized)).unwrap());
    let bias = (operands > 1).then(|| g.input("bias", ty(normalized)).unwrap());
    let y = g
        .layer_norm("y", x, normalized, epsilon.unwrap_or(0.5), scale, bias)
        .unwrap();
    g.set_output(y).unwrap();
    if epsilon.is_none() {
        let node = g.nodes.last_mut().unwrap();
        node.attributes.remove("epsilon").unwrap();
    }
    let mut inputs = vec![input(shape, values)];
    for seed in [5, 11].into_iter().take(operands) {
        inputs.push(input(normalized, data(width, seed)));
    }
    let expected = ReferenceExecutor::new(g.clone())
        .unwrap()
        .execute_typed_outputs_positional(
            &inputs.iter().map(|t| t.value.clone()).collect::<Vec<_>>(),
        )
        .unwrap();
    let mut session = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let actual = session.execute(&inputs).unwrap();
    assert_eq!(session.stats().dispatches, 1);
    assert_eq!(actual[0].shape, shape);
    let (actual, expected) = (
        actual[0].value.as_f32().unwrap(),
        expected[0].as_f32().unwrap(),
    );
    assert_eq!(actual.len(), expected.len());
    actual
        .iter()
        .copied()
        .zip(expected.iter().copied())
        .collect()
}

// Fixed before the first comparison.
fn close_normalized(a: f32, e: f32) -> bool {
    (a - e).abs() <= 1e-5 + 1e-5 * e.abs()
}

// verifies: REQ-CUBECL-012
#[test]
fn layer_norm_matches_reference_for_axes_widths_and_operands() {
    let shapes: [(&[usize], &[usize]); 15] = [
        (&[1], &[1]),
        (&[7], &[7]),
        (&[8], &[8]),
        (&[3, 1], &[1]),
        (&[3, 7], &[7]),
        (&[67, 9], &[9]),
        (&[3, 7], &[3, 7]),
        (&[2, 3, 5], &[5]),
        (&[2, 3, 5], &[3, 5]),
        (&[2, 3, 5], &[2, 3, 5]),
        (&[2, 3, 4, 5], &[5]),
        (&[2, 3, 4, 5], &[4, 5]),
        (&[2, 3, 4, 5], &[2, 3, 4, 5]),
        (&[2, 1031], &[1031]),
        (&[1, 20_003], &[20_003]),
    ];
    for (shape, normalized) in shapes {
        for operands in 0..=2 {
            for epsilon in [None, Some(1e-5), Some(0.1)] {
                let values = data(shape.iter().product(), 2);
                for (a, e) in normalize(shape, normalized, values, operands, epsilon) {
                    assert!(
                        close_normalized(a, e),
                        "{shape:?} over {normalized:?}, {operands} operands, {epsilon:?}: {a} != {e}"
                    );
                }
            }
        }
    }
}

// verifies: REQ-CUBECL-012
#[test]
fn layer_norm_stays_finite_for_constant_and_nearly_constant_rows() {
    for width in [1, 7, 64] {
        for value in [0.0, 0.1, 2.5, -7.25] {
            let shape = [2, width];
            for (a, e) in normalize(&shape, &[width], vec![value; 2 * width], 2, None) {
                assert!(close_normalized(a, e), "constant {value}: {a} != {e}");
            }
            let nearly = (0..2 * width)
                .map(|i| value + (i % 3) as f32 * 1e-4)
                .collect();
            for (a, e) in normalize(&shape, &[width], nearly, 0, Some(1e-3)) {
                assert!(close_normalized(a, e), "near {value}: {a} != {e}");
            }
        }
        // One rounding step of a large mean is divided by sqrt(epsilon), so the
        // reference itself is only accurate to this bound.
        let large = 1000.1f32;
        let bound = 4.0 * large * f32::EPSILON / 1e-5f32.sqrt();
        for (a, e) in normalize(&[width], &[width], vec![large; width], 0, None) {
            assert!(a.is_finite() && (a - e).abs() <= bound, "{a} != {e}");
        }
        // The epsilon is subnormal and would vanish on Metal.
        for (a, e) in normalize(&[width], &[width], vec![2.5; width], 0, Some(1e-40)) {
            assert_eq!((a, e), (0.0, 0.0));
        }
    }
}

// JSON writes a whole-number epsilon as an integer attribute.
// verifies: REQ-CUBECL-012
#[test]
fn layer_norm_accepts_an_integer_epsilon() {
    let mut g = Graph::new("integer_epsilon");
    let x = g.input("x", ty(&[2, 3])).unwrap();
    let y = g.layer_norm("y", x, [3], 0.5, None, None).unwrap();
    g.set_output(y).unwrap();
    g.nodes
        .last_mut()
        .unwrap()
        .attributes
        .insert("epsilon".into(), g0_ir::AttributeValue::Int(1));
    let inputs = [input(&[2, 3], data(6, 2))];
    let reference = ReferenceExecutor::new(g.clone()).unwrap();
    let mut session = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    compare(&g, &inputs, &session.execute(&inputs).unwrap(), &reference);
}

// verifies: REQ-CUBECL-012
#[test]
fn layer_norm_keeps_special_values_within_their_row() {
    let values = vec![
        f32::NAN,
        1.,
        2.,
        f32::INFINITY,
        1.,
        2.,
        f32::NEG_INFINITY,
        f32::INFINITY,
        2.,
        1e30,
        -1e30,
        3.,
        1.,
        2.,
        4.,
    ];
    let pairs = normalize(&[5, 3], &[3], values, 0, None);
    for (i, (a, e)) in pairs.into_iter().enumerate() {
        assert_eq!(e.is_nan(), i < 9, "reference value {i}");
        assert!(
            if e.is_nan() {
                a.is_nan()
            } else {
                close_normalized(a, e)
            },
            "value {i}: {a} != {e}"
        );
    }
}

/// Pre-norm transformer block with unmasked multi-head attention, residual
/// connections and a ReLU feed-forward layer of twice the model width.
fn transformer_block(batch: usize, tokens: usize, width: usize, heads: usize) -> Graph {
    fn weight(g: &mut Graph, name: &str, shape: &[usize], seed: usize) -> ValueId {
        let values = data(shape.iter().product(), seed);
        let values: Vec<f32> = values.into_iter().map(|v| v * 0.3).collect();
        g.constant_f32(name, ty(shape), values).unwrap()
    }
    fn dense(g: &mut Graph, name: &str, x: ValueId, from: usize, to: usize) -> ValueId {
        let seed = name.bytes().map(usize::from).sum();
        let w = weight(g, &format!("{name}.weight"), &[from, to], seed);
        let b = weight(g, &format!("{name}.bias"), &[to], seed + 1);
        let y = g.matmul(format!("{name}.matmul"), x, w).unwrap();
        g.add(name, y, b).unwrap()
    }
    fn norm(g: &mut Graph, name: &str, x: ValueId, width: usize) -> ValueId {
        let scale = weight(g, &format!("{name}.scale"), &[width], 9);
        let bias = weight(g, &format!("{name}.bias"), &[width], 4);
        g.layer_norm(name, x, [width], 1e-5, Some(scale), Some(bias))
            .unwrap()
    }
    let head = width / heads;
    let mut g = Graph::new("transformer_block");
    let x = g.input("x", ty(&[batch, tokens, width])).unwrap();
    let n = norm(&mut g, "norm1", x, width);
    let mut split = |name: &str, perm: [usize; 4]| {
        let y = dense(&mut g, name, n, width, width);
        let y = g
            .reshape(format!("{name}.split"), y, [batch, tokens, heads, head])
            .unwrap();
        g.transpose(format!("{name}.heads"), y, perm).unwrap()
    };
    let q = split("query", [0, 2, 1, 3]);
    let k = split("key", [0, 2, 3, 1]);
    let v = split("value", [0, 2, 1, 3]);
    let scores = g.matmul("scores", q, k).unwrap();
    let root = g
        .constant_f32("root", ty(&[]), vec![(head as f32).sqrt()])
        .unwrap();
    let scaled = g.div("scaled", scores, root).unwrap();
    let attention = g.softmax("attention", scaled).unwrap();
    let context = g.matmul("context", attention, v).unwrap();
    let joined = g.transpose("joined", context, [0, 2, 1, 3]).unwrap();
    let joined = g.reshape("merged", joined, [batch, tokens, width]).unwrap();
    let projected = dense(&mut g, "projection", joined, width, width);
    let h = g.add("residual1", x, projected).unwrap();
    let n = norm(&mut g, "norm2", h, width);
    let f = dense(&mut g, "expand", n, width, 2 * width);
    let f = g.relu("expand.relu", f).unwrap();
    let f = dense(&mut g, "contract", f, 2 * width, width);
    let y = g.add("residual2", h, f).unwrap();
    g.set_output(y).unwrap();
    g
}

// verifies: REQ-CUBECL-013
#[test]
fn multi_head_transformer_block_matches_reference_in_session_and_runner() {
    // The feed-forward MatMul, bias and ReLU fuse, which saves two dispatches.
    // With a single token the transposes move no data, so the generic optimizer
    // also merges four reshape and transpose pairs.
    for (batch, tokens, width, heads, optimized) in
        [(2, 5, 8, 2, 27), (3, 7, 12, 3, 27), (2, 1, 8, 4, 23)]
    {
        let g = transformer_block(batch, tokens, width, heads);
        let reference = ReferenceExecutor::new(g.clone()).unwrap();
        let shape = [batch, tokens, width];
        let count = shape.iter().product::<usize>();
        let calls: Vec<_> = [2, 8, 21]
            .into_iter()
            .map(|seed| vec![input(&shape, data(count, seed))])
            .collect();
        for (no_optimize, dispatches) in [(false, optimized), (true, 29)] {
            let options = EmitOptions::new().with_no_optimize(no_optimize);
            let mut session = CubeClSession::prepare(&g, &options, 0).unwrap();
            for inputs in &calls {
                let output = session.execute(inputs).unwrap();
                compare(&g, inputs, &output, &reference);
            }
            assert_eq!(session.stats().dispatches, dispatches * calls.len());
        }
        let folder = temp_folder(&format!("transformer-{batch}-{tokens}-{heads}"));
        let outputs = run_cli(&g, &folder, &calls);
        assert_eq!(outputs.len(), calls.len());
        for (inputs, output) in calls.iter().zip(outputs) {
            compare(&g, inputs, &output, &reference);
        }
        std::fs::remove_dir_all(folder).unwrap();
    }
}

// verifies: REQ-CUBECL-005
// verifies: REQ-CUBECL-013
#[test]
fn transformer_block_keeps_buffers_and_intermediates_on_the_device() {
    let shape = [2, 5, 8];
    let g = transformer_block(shape[0], shape[1], shape[2], 2);
    let reference = ReferenceExecutor::new(g.clone()).unwrap();
    let mut session = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let before = session.stats();
    let mut warm = None;
    for call in 0..200 {
        let inputs = [input(&shape, data(80, call % 11))];
        let output = session.execute(&inputs).unwrap();
        compare(&g, &inputs, &output, &reference);
        if call == 19 {
            warm = Some(session.allocator_usage());
        }
    }
    let (warm, last) = (warm.unwrap(), session.allocator_usage());
    assert_eq!(warm.number_allocs, last.number_allocs);
    assert_eq!(warm.bytes_in_use, last.bytes_in_use);
    assert_eq!(warm.bytes_reserved, last.bytes_reserved);
    let after = session.stats();
    assert_eq!(after.preparations, 1);
    assert_eq!(after.logical_buffers, before.logical_buffers);
    assert_eq!(after.logical_bytes, before.logical_bytes);
    assert_eq!(after.constant_uploads, before.constant_uploads);
    // Only the input travels to the device and only the output returns.
    assert_eq!(after.input_uploads, 200);
    assert_eq!(after.output_reads, 200);
    assert_eq!(after.output_read_bytes, 200 * 80 * 4);
}

// verifies: REQ-CUBECL-002
// verifies: REQ-CUBECL-013
#[test]
fn transformer_extensions_outside_the_profile_are_rejected() {
    let typed = |dtype, shape: &[usize]| TensorType::new(dtype, shape.to_vec());
    let mut graphs = Vec::new();

    let mut g = Graph::new("boolean_mask");
    let scores = g.input("scores", ty(&[2, 2, 5, 5])).unwrap();
    let mask = g.input("mask", typed(DType::Bool, &[2, 1, 5, 5])).unwrap();
    let blocked = g.constant_f32("blocked", ty(&[]), vec![-1e9]).unwrap();
    let y = g.where_select("y", mask, scores, blocked).unwrap();
    graphs.push((g, y));

    let mut g = Graph::new("gelu");
    let x = g.input("x", ty(&[2, 5, 8])).unwrap();
    let y = g.gelu("y", x).unwrap();
    graphs.push((g, y));

    let mut g = Graph::new("token_embedding");
    let table = g.constant_f32("table", ty(&[11, 8]), data(88, 3)).unwrap();
    let ids = g.input("ids", typed(DType::Int64, &[2, 5])).unwrap();
    let y = g.gather("y", table, ids, 0).unwrap();
    graphs.push((g, y));

    let mut g = Graph::new("subtraction");
    let x = g.input("x", ty(&[2, 5, 8])).unwrap();
    let y = g.sub("y", x, x).unwrap();
    graphs.push((g, y));

    for (mut g, y) in graphs {
        g.set_output(y).unwrap();
        for no_optimize in [false, true] {
            let options = EmitOptions::new().with_no_optimize(no_optimize);
            let error = CubeClSession::prepare(&g, &options, 0).err();
            // A boolean mask is a Where outside the NaN-preserving ReLU form.
            assert!(
                matches!(
                    error,
                    Some(
                        BackendError::UnsupportedDType { .. }
                            | BackendError::UnsupportedOperation { .. }
                    )
                ) || format!("{error:?}").contains("NaN-preserving ReLU"),
                "{}: {error:?}",
                g.name
            );
        }
    }
}

// verifies: REQ-CUBECL-002
#[test]
fn nonlast_softmax_is_rejected() {
    let mut g = Graph::new("axis");
    let x = g.input("x", ty(&[2, 3])).unwrap();
    let y = g.softmax_with_axis("y", x, 0).unwrap();
    g.set_output(y).unwrap();
    assert!(prepare_graph(&g, true).is_err());
}

// verifies: REQ-CUBECL-008
#[test]
fn runner_rejects_bad_second_invocation_without_partial_output() {
    let folder = temp_folder("runner-errors");
    let mut g = Graph::new("runner_errors");
    let x = g.input("x", ty(&[2])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    let graph = folder.join("graph.json");
    std::fs::write(&graph, g0_ir::serialization::json::to_json(&g)).unwrap();
    let input = folder.join("inputs.json");
    std::fs::write(&input,r#"[[{"dtype":"float32","shape":[2],"data":[1,-2]}],[{"dtype":"float32","shape":[2],"data":[1]}]]"#).unwrap();
    let bad = std::process::Command::new(runner())
        .arg(&graph)
        .arg("--inputs")
        .arg(&input)
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("does not match prepared FP32 tensor"));
    let bad = std::process::Command::new(runner())
        .arg(&graph)
        .arg("--invalid")
        .arg(&input)
        .output()
        .unwrap();
    assert!(!bad.status.success());
    assert!(bad.stdout.is_empty());
    std::fs::write(
        &input,
        r#"[[{"dtype":"float32","shape":[2],"data":[1,-2]}]]"#,
    )
    .unwrap();
    let run = |no_optimize: bool| {
        let mut command = std::process::Command::new(runner());
        command.arg(&graph).arg("--inputs").arg(&input);
        if no_optimize {
            command.arg("--no-optimize");
        }
        let result = command.output().unwrap();
        assert!(result.status.success());
        result.stdout
    };
    assert_eq!(run(false), run(true));
    std::fs::remove_dir_all(folder).unwrap();
}

// verifies: REQ-CUBECL-006
// verifies: REQ-CUBECL-007
#[test]
fn fused_dense_matches_unfused_variants_and_preserves_observable_values() {
    for (m, k, n) in [(1, 13, 7), (9, 17, 13), (37, 19, 65), (32, 128, 64)] {
        for (expose_mm, expose_add, fanout, reversed) in [
            (false, false, false, false),
            (false, false, false, true),
            (true, false, false, false),
            (false, true, false, false),
            (false, false, true, false),
        ] {
            let mut g = Graph::new("fusion");
            let x = g.input("x", ty(&[m, k])).unwrap();
            let b = g.input("bias", ty(&[n])).unwrap();
            let w = g.constant_f32("w", ty(&[k, n]), data(k * n, 3)).unwrap();
            let mm = g.matmul("mm", x, w).unwrap();
            let a = if reversed {
                g.add("add", b, mm)
            } else {
                g.add("add", mm, b)
            }
            .unwrap();
            let y = g.relu("relu", a).unwrap();
            g.set_output(y).unwrap();
            if expose_mm {
                g.set_output(mm).unwrap();
            }
            if expose_add {
                g.set_output(a).unwrap();
            }
            if fanout {
                let extra = g.mul("fanout", mm, b).unwrap();
                g.set_output(extra).unwrap();
            }
            let reference = ReferenceExecutor::new(g.clone()).unwrap();
            let mut baseline = CubeClSession::prepare_with_rows(
                &g,
                &EmitOptions::new().with_no_optimize(true),
                0,
                Some(1),
            )
            .unwrap();
            for rows in [1, 4, 8] {
                let mut session =
                    CubeClSession::prepare_with_rows(&g, &EmitOptions::new(), 0, Some(rows))
                        .unwrap();
                let before = baseline.stats().dispatches;
                for seed in [2, 8] {
                    let inputs = [
                        input(&[m, k], data(m * k, seed)),
                        input(&[n], data(n, seed)),
                    ];
                    let expected = baseline.execute(&inputs).unwrap();
                    let actual = session.execute(&inputs).unwrap();
                    compare(&g, &inputs, &actual, &reference);
                    for (a, e) in actual.iter().zip(expected) {
                        for (&a, &e) in a
                            .value
                            .as_f32()
                            .unwrap()
                            .iter()
                            .zip(e.value.as_f32().unwrap())
                        {
                            assert!((a - e).abs() <= 1e-4 + 1e-4 * e.abs());
                        }
                    }
                }
                assert_eq!(
                    baseline.stats().dispatches - before,
                    if fanout { 8 } else { 6 }
                );
                if expose_mm || expose_add || fanout {
                    assert_eq!(
                        session.stats().dispatches,
                        baseline.stats().dispatches - before
                    );
                } else {
                    assert_eq!(session.stats().dispatches, 2);
                    assert!(session.stats().logical_buffers < baseline.stats().logical_buffers);
                    assert!(session.stats().logical_bytes < baseline.stats().logical_bytes);
                }
            }
        }
    }
}

// verifies: REQ-CUBECL-006
// verifies: REQ-CUBECL-007
#[test]
fn fused_relu_matches_unfused_special_values() {
    let mut g = Graph::new("special-fusion");
    let x = g.input("x", ty(&[1, 1])).unwrap();
    let w = g.input("w", ty(&[1, 7])).unwrap();
    let b = g.input("bias", ty(&[7])).unwrap();
    let mm = g.matmul("mm", x, w).unwrap();
    let a = g.add("bias_add", mm, b).unwrap();
    let y = g.relu("relu", a).unwrap();
    g.set_output(y).unwrap();
    let inputs = [
        input(&[1, 1], vec![1.]),
        input(
            &[1, 7],
            vec![
                f32::NAN,
                f32::INFINITY,
                f32::NEG_INFINITY,
                -0.,
                0.,
                f32::MAX,
                -f32::MAX,
            ],
        ),
        input(&[7], vec![0., 0., 0., -0., 0., f32::MAX, -f32::MAX]),
    ];
    let mut baseline =
        CubeClSession::prepare(&g, &EmitOptions::new().with_no_optimize(true), 0).unwrap();
    let mut fused = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let expected = baseline.execute(&inputs).unwrap();
    let actual = fused.execute(&inputs).unwrap();
    let reference = ReferenceExecutor::new(g)
        .unwrap()
        .execute_typed_outputs_positional(
            &inputs.iter().map(|t| t.value.clone()).collect::<Vec<_>>(),
        )
        .unwrap();
    for ((&a, &e), &r) in actual[0]
        .value
        .as_f32()
        .unwrap()
        .iter()
        .zip(expected[0].value.as_f32().unwrap())
        .zip(reference[0].as_f32().unwrap())
    {
        assert_eq!(a.to_bits(), e.to_bits());
        assert_eq!(a.to_bits(), r.to_bits());
    }
    assert_eq!(fused.stats().dispatches, 1);
}

// verifies: REQ-CUBECL-005
// verifies: REQ-CUBECL-006
#[test]
fn fused_storage_preserves_live_temporary_inputs() {
    let mut g = Graph::new("fusion_storage");
    let x = g.input("x", ty(&[9, 7])).unwrap();
    let bias = g.input("bias", ty(&[7])).unwrap();
    let bias = g.relu("positive_bias", bias).unwrap();
    let mut hidden = g.relu("positive_input", x).unwrap();
    for i in 0..2 {
        let w = g
            .constant_f32(format!("w{i}"), ty(&[7, 7]), data(49, i))
            .unwrap();
        let mm = g.matmul(format!("mm{i}"), hidden, w).unwrap();
        let a = g.add(format!("add{i}"), mm, bias).unwrap();
        hidden = g.relu(format!("relu{i}"), a).unwrap();
    }
    g.set_output(hidden).unwrap();
    let reference = ReferenceExecutor::new(g.clone()).unwrap();
    let mut session = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
    let mut baseline =
        CubeClSession::prepare(&g, &EmitOptions::new().with_no_optimize(true), 0).unwrap();
    for seed in [2, 8, 0] {
        let inputs = [input(&[9, 7], data(63, seed)), input(&[7], data(7, seed))];
        let actual = session.execute(&inputs).unwrap();
        let expected = baseline.execute(&inputs).unwrap();
        compare(&g, &inputs, &actual, &reference);
        assert_eq!(actual, expected);
        let uploads = session.stats().input_uploads;
        let (resident, _) = session.execute_resident_profiled().unwrap();
        assert_eq!(actual, resident);
        assert_eq!(uploads, session.stats().input_uploads);
    }
    assert_eq!(baseline.stats().dispatches, 3 * 8);
    assert_eq!(session.stats().dispatches, 6 * 4);
    assert!(session.stats().logical_buffers <= baseline.stats().logical_buffers);
    assert!(session.stats().logical_bytes <= baseline.stats().logical_bytes);
}

fn runtime_model(graph: &Graph, symbols: &[(usize, &str)], bounds: &str) -> g0_ir::RuntimeGraph {
    g0_ir::RuntimeGraph::from_json(&runtime_envelope(graph, symbols, bounds)).unwrap()
}

/// Runtime envelope of a concrete graph: every listed extent becomes a symbol
/// in shapes and integer attributes. Constants keep their fixed shapes.
fn runtime_envelope(graph: &Graph, symbols: &[(usize, &str)], bounds: &str) -> String {
    use serde_json::Value;
    let mut document: Value =
        serde_json::from_str(&g0_ir::serialization::json::to_json(graph)).unwrap();
    let replace = |list: &mut Value| {
        for item in list.as_array_mut().unwrap() {
            for &(size, name) in symbols {
                if item.as_u64() == Some(size as u64) {
                    *item = name.into();
                }
            }
        }
    };
    for value in document["values"].as_array_mut().unwrap() {
        if value["data"].is_null() {
            replace(&mut value["tensor"]["shape"]);
        }
    }
    for node in document["nodes"].as_array_mut().unwrap() {
        for name in ["shape", "normalized_shape"] {
            if let Some(shape) = node["attributes"].get_mut(name) {
                replace(shape);
            }
        }
    }
    let envelope = serde_json::json!({
        "runtime_version": 1,
        "graph": document,
        "dimensions": serde_json::from_str::<Value>(bounds).unwrap(),
        "anonymous_sources": {},
    });
    envelope.to_string()
}

// verifies: REQ-CUBECL-017
#[test]
fn runner_runs_one_runtime_envelope_with_several_shapes_and_external_weights() {
    let folder = temp_folder("runtime-runner");
    let mut graph = Graph::new("mlp");
    let x = graph.input("x", ty(&[101, 13])).unwrap();
    let mut builder = WeightPackageBuilder::new();
    let mut weights = Vec::new();
    for (i, (name, shape)) in [("w1", vec![13, 17]), ("b1", vec![17]), ("w2", vec![17, 7])]
        .into_iter()
        .enumerate()
    {
        let values = data(shape.iter().product(), i + 2);
        let bytes: Vec<u8> = values.iter().flat_map(|x| x.to_le_bytes()).collect();
        builder
            .add(name, WeightStorageDType::Float32, values.len(), bytes)
            .unwrap();
        weights.push(graph.constant_f32(name, ty(&shape), values).unwrap());
    }
    let a = graph.matmul("matmul1", x, weights[0]).unwrap();
    let b = graph.add("bias1", a, weights[1]).unwrap();
    let h = graph.relu("hidden", b).unwrap();
    let y = graph.matmul("matmul2", h, weights[2]).unwrap();
    graph.set_output(y).unwrap();
    for (id, reference) in weights
        .iter()
        .zip(builder.write_to(folder.join("mlp.girw")).unwrap())
    {
        graph.values[id.0].data = Some(g0_ir::TensorData::External(reference));
    }
    let envelope = runtime_envelope(&graph, &[(101, "B")], r#"{"B":{"min":1,"max":40}}"#);
    // The plugin checks the model and its weights and passes the envelope on.
    let prepared = folder.join("prepared");
    let args = [
        "--weights".into(),
        folder.display().to_string(),
        "--out".into(),
        prepared.display().to_string(),
        "--".into(),
        "--bundle".into(),
    ];
    g0_ir::plugin::serve_with(&g0_ir_cubecl::CubeClBackend, &args, || Ok(envelope.clone()))
        .unwrap();
    let path = prepared.join("graph.json");
    assert_eq!(std::fs::read_to_string(&path).unwrap(), envelope);
    let error =
        g0_ir::plugin::serve_with(&g0_ir_cubecl::CubeClBackend, &[], || Ok(envelope.clone()))
            .unwrap_err();
    assert!(error.contains("--weights"), "{error}");

    let batches = [1, 9, 37, 9, 1];
    let invocations: Vec<_> = batches
        .iter()
        .map(|&b| vec![input(&[b, 13], data(b * 13, b))])
        .collect();
    let write_inputs = |invocations: &[Vec<RuntimeTensor>]| {
        let document: Vec<Vec<_>> = invocations
            .iter()
            .map(|inputs| {
                inputs
                    .iter()
                    .map(|t| {
                        serde_json::json!({"dtype":"float32","shape":t.shape,"data":t.value.as_f32().unwrap()})
                    })
                    .collect()
            })
            .collect();
        let file = folder.join("inputs.json");
        std::fs::write(&file, serde_json::to_vec(&document).unwrap()).unwrap();
        file
    };
    let run = |graph: &std::path::Path, inputs: &std::path::Path| {
        std::process::Command::new(runner())
            .arg(graph)
            .arg("--weights")
            .arg(&folder)
            .arg("--inputs")
            .arg(inputs)
            .output()
            .unwrap()
    };
    let result = run(&path, &write_inputs(&invocations));
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    let output: serde_json::Value = serde_json::from_slice(&result.stdout).unwrap();
    let model = g0_ir::RuntimeGraph::from_json(&envelope).unwrap();
    let mut reference =
        g0_ir::RuntimeSession::with_resolver(model.clone(), FileWeightResolver::new(&folder));
    let mut session =
        CubeClRuntimeSession::new(model, &EmitOptions::new().with_weights_dir(&folder), 0).unwrap();
    assert_eq!(output.as_array().unwrap().len(), batches.len());
    for (inputs, call) in invocations.iter().zip(output.as_array().unwrap()) {
        let tensor = &call[0];
        let actual = input(
            &serde_json::from_value::<Vec<usize>>(tensor["shape"].clone()).unwrap(),
            serde_json::from_value(tensor["data"].clone()).unwrap(),
        );
        assert_close(
            std::slice::from_ref(&actual),
            &reference.execute(inputs).unwrap(),
        );
        // The runner gives the results of one runtime session.
        assert_same_bits(&[actual], &session.execute(inputs).unwrap(), "runner");
    }
    assert_eq!(session.stats().preparations, 3);

    // A shape outside the bounds fails the whole file without output.
    let bad = run(
        &path,
        &write_inputs(&[
            invocations[0].clone(),
            vec![input(&[41, 13], data(41 * 13, 1))],
        ]),
    );
    assert!(!bad.status.success() && bad.stdout.is_empty());
    assert!(String::from_utf8_lossy(&bad.stderr).contains("B"));
    // An invalid Scan program fails before any output (scan_test.rs runs
    // valid programs).
    let scan = folder.join("scan.json");
    std::fs::write(
        &scan,
        r#"{"runtime_version": 2, "name": "scan", "inputs": [], "outputs": [], "length": 1, "body": {}}"#,
    )
    .unwrap();
    let bad = run(&scan, &write_inputs(&invocations));
    assert!(!bad.status.success() && bad.stdout.is_empty());
    assert!(
        String::from_utf8_lossy(&bad.stderr).contains("--budget"),
        "{}",
        String::from_utf8_lossy(&bad.stderr)
    );
    std::fs::remove_dir_all(folder).unwrap();
}

// verifies: REQ-CUBECL-017
#[test]
fn runtime_session_checks_models_when_loaded_and_shapes_when_bound() {
    let load = |graph: &Graph, symbols: &[(usize, &str)]| {
        CubeClRuntimeSession::new(
            runtime_model(graph, symbols, r#"{"B":{}}"#),
            &EmitOptions::new(),
            0,
        )
    };
    let mut g = Graph::new("rank");
    let x = g.input("x", ty(&[101, 2, 1, 2, 3])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    let error = load(&g, &[(101, "B")]).err().unwrap().to_string();
    assert!(error.contains("rank 5"), "{error}");
    let mut g = Graph::new("operation");
    let x = g.input("x", ty(&[101, 3])).unwrap();
    let y = g.sigmoid("y", x).unwrap();
    g.set_output(y).unwrap();
    let error = load(&g, &[(101, "B")]).err().unwrap().to_string();
    assert!(error.contains("Sigmoid"), "{error}");
    // Zero extents depend on the bound shape.
    let mut g = Graph::new("zero");
    let x = g.input("x", ty(&[101, 3])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    let mut session = load(&g, &[(101, "B")]).unwrap();
    let error = session.execute(&[input(&[0, 3], vec![])]).unwrap_err();
    assert!(error.to_string().contains("unsupported shape"), "{error}");
    let inputs = [input(&[2, 3], data(6, 1))];
    assert_eq!(session.execute(&inputs).unwrap()[0].shape, [2, 3]);
}

/// x [B, 13] through one dense layer; B stands for 101.
fn dense_model(bounds: &str) -> g0_ir::RuntimeGraph {
    let mut g = Graph::new("dense");
    let x = g.input("x", ty(&[101, 13])).unwrap();
    let w = g.constant_f32("w", ty(&[13, 7]), data(91, 3)).unwrap();
    let b = g.constant_f32("b", ty(&[7]), data(7, 5)).unwrap();
    let y = g.matmul("mm", x, w).unwrap();
    let y = g.add("add", y, b).unwrap();
    let y = g.relu("relu", y).unwrap();
    g.set_output(y).unwrap();
    runtime_model(&g, &[(101, "B")], bounds)
}

fn rows(count: usize, seed: usize) -> [RuntimeTensor; 1] {
    [input(&[count, 13], data(count * 13, seed))]
}

fn assert_close(actual: &[RuntimeTensor], expected: &[RuntimeTensor]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!((&a.dtype, &a.shape), (&e.dtype, &e.shape));
        for (a, e) in a.value.to_f32().iter().zip(e.value.to_f32()) {
            assert!((a - e).abs() <= 1e-4 + 1e-4 * e.abs(), "{a} != {e}");
        }
    }
}

// verifies: REQ-CUBECL-014
#[test]
fn runtime_session_shares_weights_and_reuses_plans_across_shapes() {
    let model = g0_ir::RuntimeGraph::from_json(
        &std::fs::read_to_string(fixture("runtime-attention.json")).unwrap(),
    )
    .unwrap();
    for no_optimize in [false, true] {
        let options = EmitOptions::new().with_no_optimize(no_optimize);
        let mut session = CubeClRuntimeSession::new(model.clone(), &options, 0).unwrap();
        let mut reference = g0_ir::RuntimeSession::new(model.clone());
        for (call, (b, s)) in [(1, 3), (4, 7), (2, 1), (1, 3)].into_iter().enumerate() {
            let shape = [b, s, 4];
            let inputs = [3, 8].map(|seed| input(&shape, data(b * s * 4, seed + call)));
            let actual = session.execute(&inputs).unwrap();
            assert_close(&actual, &reference.execute(&inputs).unwrap());
        }
        let stats = session.stats();
        assert_eq!((stats.preparations, stats.cached_plans), (3, 3));
        assert_eq!(stats.constant_uploads, 1);
        assert_eq!((stats.invocations, stats.input_uploads), (4, 8));
    }
}

// verifies: REQ-CUBECL-014
#[test]
fn runtime_transformer_uploads_its_weights_once_for_all_shapes() {
    let graph = transformer_block(101, 103, 8, 2);
    let model = runtime_model(&graph, &[(101, "B"), (103, "S")], r#"{"B":{},"S":{}}"#);
    let mut session = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0).unwrap();
    let mut reference = g0_ir::RuntimeSession::new(model);
    let mut uploads = None;
    // One token merges reshapes, so plans differ between shapes.
    for (b, s) in [(2, 5), (1, 1), (3, 7), (2, 5), (1, 1)] {
        let inputs = [input(&[b, s, 8], data(b * s * 8, b + s))];
        let actual = session.execute(&inputs).unwrap();
        assert_close(&actual, &reference.execute(&inputs).unwrap());
        let stats = session.stats();
        assert_eq!(
            *uploads.get_or_insert((stats.constant_uploads, stats.constant_bytes)),
            (stats.constant_uploads, stats.constant_bytes)
        );
    }
    assert_eq!(session.stats().preparations, 3);
}

// verifies: REQ-CUBECL-014
#[test]
fn runtime_session_reads_external_weights_only_for_the_first_shape() {
    let folder = temp_folder("runtime-weights");
    std::fs::create_dir_all(&folder).unwrap();
    let mut builder = WeightPackageBuilder::new();
    for (name, count, seed) in [("w", 91, 3), ("unused", 4, 1)] {
        let bytes: Vec<u8> = data(count, seed)
            .iter()
            .flat_map(|v| v.to_le_bytes())
            .collect();
        builder
            .add(name, WeightStorageDType::Float32, count, bytes)
            .unwrap();
    }
    let references = builder.write_to(folder.join("w.girw")).unwrap();
    let mut g = Graph::new("external");
    let x = g.input("x", ty(&[101, 13])).unwrap();
    let w = g
        .constant_external("w", ty(&[13, 7]), references[0].clone())
        .unwrap();
    g.constant_external("unused", ty(&[4]), references[1].clone())
        .unwrap();
    let y = g.matmul("y", x, w).unwrap();
    g.set_output(y).unwrap();
    let model = runtime_model(&g, &[(101, "B")], r#"{"B":{}}"#);
    let options = EmitOptions::new().with_weights_dir(&folder);
    let mut session = CubeClRuntimeSession::new(model.clone(), &options, 0).unwrap();
    let mut reference =
        g0_ir::RuntimeSession::with_resolver(model.clone(), FileWeightResolver::new(&folder));
    let expected: Vec<_> = [2, 5]
        .map(|b| reference.execute(&rows(b, b)).unwrap())
        .into();
    assert_close(&session.execute(&rows(2, 2)).unwrap(), &expected[0]);
    std::fs::remove_dir_all(&folder).unwrap();
    assert_close(&session.execute(&rows(5, 5)).unwrap(), &expected[1]);
    assert_eq!(session.stats().constant_uploads, 1);
    let mut missing = CubeClRuntimeSession::new(model, &options, 0).unwrap();
    assert!(missing.execute(&rows(2, 2)).is_err());
    assert_eq!(missing.stats(), Default::default());
}

// verifies: REQ-CUBECL-014
#[test]
fn runtime_session_shares_only_bit_identical_model_constants() {
    let mut g = Graph::new("constants");
    let x = g.input("x", ty(&[101])).unwrap();
    let plus = g.constant_f32("plus", ty(&[]), vec![0.0]).unwrap();
    let minus = g.constant_f32("minus", ty(&[]), vec![-0.0]).unwrap();
    let a = g.constant_f32("a", ty(&[]), vec![1.5]).unwrap();
    let b = g.constant_f32("b", ty(&[]), vec![2.0]).unwrap();
    let folded = g.mul("folded", a, b).unwrap();
    for (name, op) in [("up", plus), ("down", minus)] {
        let y = g.div(name, x, op).unwrap();
        g.set_output(y).unwrap();
    }
    let y = g.mul("scaled", x, folded).unwrap();
    g.set_output(y).unwrap();
    let model = runtime_model(&g, &[(101, "B")], r#"{"B":{}}"#);
    let mut session = CubeClRuntimeSession::new(model, &EmitOptions::new(), 0).unwrap();
    for count in [2, 3] {
        let output = session
            .execute(&[input(&[count], vec![1.0; count])])
            .unwrap();
        let values: Vec<_> = output.iter().map(|t| t.value.to_f32()).collect();
        assert_eq!(values[0], vec![f32::INFINITY; count]);
        assert_eq!(values[1], vec![f32::NEG_INFINITY; count]);
        assert_eq!(values[2], vec![3.0; count]);
        // The folded product is derived from model constants and shared too,
        // uploaded with the first shape.
        assert_eq!(session.stats().constant_uploads, 3);
        assert_eq!(session.stats().constant_bytes, 12);
    }
}

// verifies: REQ-CUBECL-014
#[test]
fn runtime_session_rejects_invalid_calls_before_writing_and_stays_usable() {
    let attention = g0_ir::RuntimeGraph::from_json(
        &std::fs::read_to_string(fixture("runtime-attention.json")).unwrap(),
    )
    .unwrap();
    let mut session = CubeClRuntimeSession::new(attention, &EmitOptions::new(), 0).unwrap();
    let pair = |x: &[usize], v: &[usize]| {
        [x, v].map(|shape| input(shape, data(shape.iter().product(), 3)))
    };
    session.execute(&pair(&[1, 3, 4], &[1, 3, 4])).unwrap();
    let before = session.stats();
    let conflicting = session.execute(&pair(&[2, 3, 4], &[2, 5, 4])).unwrap_err();
    assert!(conflicting.to_string().contains("conflicting"));
    assert!(session.execute(&pair(&[2, 3, 5], &[2, 3, 5])).is_err());
    assert!(session.execute(&pair(&[6, 4], &[6, 4])).is_err());
    assert!(session.execute(&pair(&[2, 0, 4], &[2, 0, 4])).is_err());
    assert!(session.execute(&pair(&[2, 3, 4], &[2, 3, 4])[..1]).is_err());
    assert_eq!(session.stats(), before);
    session.execute(&pair(&[1, 3, 4], &[1, 3, 4])).unwrap();

    let model = dense_model(r#"{"B":{"min":2,"max":6}}"#);
    let mut session = CubeClRuntimeSession::new(model, &EmitOptions::new(), 0).unwrap();
    let expected = session.execute(&rows(4, 1)).unwrap();
    let before = session.stats();
    for count in [1, 7] {
        let error = session.execute(&rows(count, 1)).unwrap_err();
        assert!(error.to_string().contains("bounds"), "{error}");
    }
    let mut short = rows(5, 1);
    short[0].value = TensorValue::F32(vec![0.0; 3]);
    let mut typed = rows(5, 1);
    typed[0].dtype = DType::Float16;
    let mut stored = rows(5, 1);
    stored[0].value = TensorValue::F64(vec![0.0; 65]);
    for bad in [short, typed, stored] {
        assert!(session.execute(&bad).is_err());
    }
    assert_eq!(session.stats(), before);
    assert_eq!(session.execute(&rows(4, 1)).unwrap(), expected);
    assert_eq!(session.stats().preparations, 1);
}

// verifies: REQ-CUBECL-015
#[test]
fn runtime_session_keeps_eight_recent_plans_and_accounts_for_their_buffers() {
    let model = dense_model(r#"{"B":{}}"#);
    let mut session = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0).unwrap();
    let mut reference = g0_ir::RuntimeSession::new(model.clone());
    let mut check = |session: &mut CubeClRuntimeSession, count: usize| {
        let inputs = rows(count, count);
        let actual = session.execute(&inputs).unwrap();
        assert_close(&actual, &reference.execute(&inputs).unwrap());
    };
    for count in 1..=8 {
        check(&mut session, count);
    }
    // Shape 1 becomes the most recent one, so shape 2 is evicted next.
    check(&mut session, 1);
    assert_eq!(session.stats().preparations, 8);
    check(&mut session, 9);
    assert_eq!(session.stats().cached_plans, 8);
    check(&mut session, 1);
    assert_eq!(session.stats().preparations, 9);
    // The retained shapes are 1 and 3 to 9. Compare with concrete sessions.
    let stats = session.stats();
    let constant_bytes = (91 + 7) * 4;
    let (mut buffers, mut bytes) = (0, 0);
    for count in [1, 3, 4, 5, 6, 7, 8, 9] {
        let graph = model.specialize(&[vec![count, 13]]).unwrap();
        let concrete = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
        buffers += concrete.stats().logical_buffers - 2;
        bytes += concrete.stats().logical_bytes - constant_bytes;
    }
    assert_eq!((stats.plan_buffers, stats.plan_bytes), (buffers, bytes));
    assert_eq!(
        (stats.constant_uploads, stats.constant_bytes),
        (2, constant_bytes)
    );
    check(&mut session, 2);
    assert_eq!(session.stats().preparations, 10);
    assert_eq!(session.stats().cached_plans, 8);
}

// verifies: REQ-CUBECL-015
#[test]
fn runtime_session_keeps_plan_buffers_within_the_byte_limit() {
    let model = dense_model(r#"{"B":{}}"#);
    let plan_bytes = |count: usize| {
        let graph = model.specialize(&[vec![count, 13]]).unwrap();
        let concrete = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
        concrete.stats().logical_bytes - (91 + 7) * 4
    };
    let limit = plan_bytes(8) + plan_bytes(16);
    let mut session = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0)
        .unwrap()
        .with_plan_byte_limit(limit);
    for count in [8, 16] {
        session.execute(&rows(count, 1)).unwrap();
    }
    let full = session.stats();
    assert_eq!((full.cached_plans, full.plan_bytes), (2, limit));
    let error = session.execute(&rows(100, 1)).unwrap_err();
    assert!(error.to_string().contains("limit"), "{error}");
    assert_eq!(session.stats(), full);
    // Shape 7 is smaller than the older shape 8, which alone is evicted.
    session.execute(&rows(7, 1)).unwrap();
    let stats = session.stats();
    assert_eq!(stats.cached_plans, 2);
    assert_eq!(stats.plan_bytes, plan_bytes(16) + plan_bytes(7));
    session.execute(&rows(16, 1)).unwrap();
    assert_eq!(session.stats().preparations, stats.preparations);
}

// verifies: REQ-CUBECL-015
#[test]
fn runtime_session_allocator_is_stable_over_repeated_shape_cycles() {
    let model = dense_model(r#"{"B":{}}"#);
    let mut session = CubeClRuntimeSession::new(model, &EmitOptions::new(), 0).unwrap();
    let mut warm = None;
    for cycle in 0..40 {
        // Ten shapes exceed the cache, so every call prepares and evicts.
        for shape in 1..=10 {
            session.execute(&rows(shape * 37, shape)).unwrap();
        }
        if cycle == 9 {
            warm = Some(session.allocator_usage());
        }
    }
    let (warm, last) = (warm.unwrap(), session.allocator_usage());
    assert_eq!(session.stats().preparations, 400);
    assert_eq!(warm.bytes_reserved, last.bytes_reserved);
    assert_eq!(warm.bytes_in_use, last.bytes_in_use);
}

/// Bitwise equality of two result lists; a NaN only needs to stay NaN.
fn assert_same_bits(actual: &[RuntimeTensor], expected: &[RuntimeTensor], case: &str) {
    assert_eq!(actual.len(), expected.len(), "{case}");
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!(a.shape, e.shape, "{case}");
        let (a, e) = (a.value.as_f32().unwrap(), e.value.as_f32().unwrap());
        assert_eq!(a.len(), e.len(), "{case}");
        for (i, (a, e)) in a.iter().zip(e).enumerate() {
            assert!(
                a.to_bits() == e.to_bits() || (a.is_nan() && e.is_nan()),
                "{case} [{i}]: {a} != {e}"
            );
        }
    }
}

/// Run one concrete graph with compile-time and with runtime-size kernels.
/// Both forms agree bit for bit and dispatch and allocate alike; finite cases
/// also match the reference executor.
fn check_forms(case: &str, g: &Graph, inputs: &[RuntimeTensor], rows: &[Option<usize>]) {
    let reference = ReferenceExecutor::new(g.clone()).unwrap();
    let finite = inputs
        .iter()
        .all(|t| t.value.as_f32().unwrap().iter().all(|v| v.is_finite()));
    for no_optimize in [false, true] {
        let options = EmitOptions::new().with_no_optimize(no_optimize);
        for &rows in rows {
            let mut fixed = CubeClSession::prepare_with_rows(g, &options, 0, rows).unwrap();
            let mut runtime =
                CubeClSession::prepare_with_runtime_sizes(g, &options, 0, rows).unwrap();
            let expected = fixed.execute(inputs).unwrap();
            let actual = runtime.execute(inputs).unwrap();
            let case = format!("{case}, no_optimize {no_optimize}, rows {rows:?}");
            assert_same_bits(&actual, &expected, &case);
            if finite {
                compare(g, inputs, &actual, &reference);
            }
            let (f, r) = (fixed.stats(), runtime.stats());
            assert_eq!(
                (f.dispatches, f.logical_buffers, f.logical_bytes),
                (r.dispatches, r.logical_buffers, r.logical_bytes),
                "{case}"
            );
            assert_ne!(fixed.kernel_variants(), runtime.kernel_variants(), "{case}");
        }
    }
}

fn inputs_for(g: &Graph, seed: usize) -> Vec<RuntimeTensor> {
    g.inputs
        .iter()
        .enumerate()
        .map(|(i, id)| {
            let shape = &g.values[id.0].tensor.shape;
            input(shape, data(shape.iter().product(), seed + 3 * i))
        })
        .collect()
}

// verifies: REQ-CUBECL-016
#[test]
fn runtime_size_matmul_matches_compile_time_kernels_for_every_layout_and_row_variant() {
    let all_rows = [None, Some(1), Some(4), Some(8)];
    // (left batch axes, right batch axes, M, K, N)
    type Case = (&'static [usize], &'static [usize], usize, usize, usize);
    let cases: [Case; 12] = [
        (&[], &[], 9, 5, 7),
        (&[], &[], 1, 13, 3),
        (&[], &[], 130, 257, 129),
        (&[3], &[3], 9, 5, 7),
        (&[1], &[3], 6, 4, 5),
        (&[2, 3], &[2, 3], 9, 5, 7),
        (&[1, 3], &[2, 1], 1, 13, 3),
        (&[2, 1], &[1, 3], 9, 5, 7),
        (&[2, 3], &[], 9, 5, 7),
        (&[], &[2, 3], 7, 3, 2),
        (&[2, 3], &[3], 5, 2, 9),
        (&[1, 1], &[2, 3], 3, 3, 3),
    ];
    for (left, right, m, k, n) in cases {
        let left = [left, &[m, k]].concat();
        let right = [right, &[k, n]].concat();
        // Variable K and N: both operands are inputs.
        let mut g = Graph::new("matmul");
        let a = g.input("a", ty(&left)).unwrap();
        let b = g.input("b", ty(&right)).unwrap();
        let y = g.matmul("y", a, b).unwrap();
        g.set_output(y).unwrap();
        check_forms(
            &format!("{left:?} x {right:?}"),
            &g,
            &inputs_for(&g, 2),
            &all_rows,
        );
        // K and N fixed by the model: the right operand is a weight.
        let mut g = Graph::new("weighted");
        let a = g.input("a", ty(&left)).unwrap();
        let w = g
            .constant_f32("w", ty(&right), data(right.iter().product(), 4))
            .unwrap();
        let y = g.matmul("y", a, w).unwrap();
        g.set_output(y).unwrap();
        let case = format!("{left:?} x weight {right:?}");
        check_forms(&case, &g, &inputs_for(&g, 5), &all_rows);
    }
    // Fused and unfused dense layers, with M not divisible by any row count.
    for (left, right) in [
        (vec![2, 1, 9, 5], vec![3, 5, 7]),
        (vec![131, 257], vec![257, 130]),
    ] {
        let n = right[right.len() - 1];
        let mut g = Graph::new("dense");
        let x = g.input("x", ty(&left)).unwrap();
        let w = g
            .constant_f32("w", ty(&right), data(right.iter().product(), 3))
            .unwrap();
        let b = g.constant_f32("b", ty(&[n]), data(n, 5)).unwrap();
        let mm = g.matmul("mm", x, w).unwrap();
        let added = g.add("add", mm, b).unwrap();
        let y = g.relu("relu", added).unwrap();
        g.set_output(y).unwrap();
        check_forms(
            &format!("dense {left:?}"),
            &g,
            &inputs_for(&g, 7),
            &all_rows,
        );
    }
}

// verifies: REQ-CUBECL-016
#[test]
fn runtime_size_elementwise_and_layout_kernels_match_compile_time_kernels() {
    // Innermost extents divisible by four run in groups of four outputs.
    let pairs: [(&[usize], &[usize]); 12] = [
        (&[4, 1, 8], &[1, 3, 8]),
        (&[2, 12], &[12]),
        (&[3, 4], &[3, 1]),
        (&[], &[]),
        (&[1, 1], &[1]),
        (&[7], &[7]),
        (&[], &[2, 3]),
        (&[2, 3], &[]),
        (&[2, 3, 4, 5], &[3, 1, 5]),
        (&[4, 1, 3], &[1, 5, 1]),
        (&[1, 3, 1, 5], &[2, 1, 4, 1]),
        (&[67, 33], &[33]),
    ];
    for (left, right) in pairs {
        let mut g = Graph::new("binary");
        let a = g.input("a", ty(left)).unwrap();
        let b = g.input("b", ty(right)).unwrap();
        let sum = g.add("sum", a, b).unwrap();
        let product = g.mul("product", a, b).unwrap();
        let quotient = g.div("quotient", a, b).unwrap();
        let relu = g.relu("relu", quotient).unwrap();
        for y in [sum, product, quotient, relu] {
            g.set_output(y).unwrap();
        }
        let mut inputs = inputs_for(&g, 1);
        // Divisors in [2, 4.4] keep the reference comparison finite.
        if let TensorValue::F32(values) = &mut inputs[1].value {
            values.iter_mut().for_each(|v| *v += 3.0);
        }
        check_forms(&format!("{left:?} op {right:?}"), &g, &inputs, &[None]);
    }
    for shape in [vec![2, 3, 4, 5], vec![3, 1, 7], vec![5, 6]] {
        let rank = shape.len();
        let mut perms = vec![vec![]];
        for _ in 0..rank {
            perms = perms
                .into_iter()
                .flat_map(|p: Vec<usize>| {
                    (0..rank)
                        .filter(|a| !p.contains(a))
                        .map(|a| [p.clone(), vec![a]].concat())
                        .collect::<Vec<_>>()
                })
                .collect();
        }
        let mut g = Graph::new("layout");
        let x = g.input("x", ty(&shape)).unwrap();
        for (i, perm) in perms.iter().enumerate() {
            let t = g.transpose(format!("t{i}"), x, perm.clone()).unwrap();
            g.set_output(t).unwrap();
        }
        let count: usize = shape.iter().product();
        let r = g.reshape("r", x, [count / shape[0], shape[0]]).unwrap();
        g.set_output(r).unwrap();
        check_forms(
            &format!("layout {shape:?}"),
            &g,
            &inputs_for(&g, 4),
            &[None],
        );
    }
}

// verifies: REQ-CUBECL-016
#[test]
fn runtime_size_rows_and_reductions_match_compile_time_kernels() {
    for shape in [
        vec![1],
        vec![3, 1],
        vec![5, 7],
        vec![2, 3, 33],
        vec![2, 3, 4, 5],
        vec![2, 1031],
        vec![3, 768],
        vec![2, 4, 16],
    ] {
        let rank = shape.len();
        let mut g = Graph::new("rows");
        let x = g.input("x", ty(&shape)).unwrap();
        let softmax = g.softmax("softmax", x).unwrap();
        g.set_output(softmax).unwrap();
        for axes in 1..=rank {
            let normalized = shape[rank - axes..].to_vec();
            let width = normalized.iter().product();
            let scale = g
                .constant_f32(format!("scale{axes}"), ty(&normalized), data(width, 5))
                .unwrap();
            let bias = g
                .constant_f32(format!("bias{axes}"), ty(&normalized), data(width, 9))
                .unwrap();
            for (operands, (s, b)) in [(None, None), (Some(scale), None), (Some(scale), Some(bias))]
                .into_iter()
                .enumerate()
            {
                let y = g
                    .layer_norm(
                        format!("norm{axes}.{operands}"),
                        x,
                        normalized.clone(),
                        1e-5,
                        s,
                        b,
                    )
                    .unwrap();
                g.set_output(y).unwrap();
            }
        }
        // Every non-empty axis subset, with and without kept axes.
        for mask in 1..1usize << rank {
            let axes: Vec<i64> = (0..rank as i64).filter(|a| mask >> a & 1 == 1).collect();
            let sum = g
                .reduce_sum(format!("sum{mask}"), x, axes.clone(), false)
                .unwrap();
            let mean = g.reduce_mean(format!("mean{mask}"), x, axes, true).unwrap();
            g.set_output(sum).unwrap();
            g.set_output(mean).unwrap();
        }
        check_forms(&format!("rows {shape:?}"), &g, &inputs_for(&g, 6), &[None]);
        // Mixed magnitudes make every change of summation order visible.
        let count = shape.iter().product();
        let values = (0..count)
            .map(|i| ((i * 7919) % 1009) as f32 * 0.0123 + 1000.0 * (i % 3) as f32)
            .collect();
        check_forms(
            &format!("rows {shape:?}, mixed"),
            &g,
            &[input(&shape, values)],
            &[None],
        );
    }
    // Special values keep their position and kind in both forms.
    let mut g = Graph::new("special");
    let x = g.input("x", ty(&[4, 3])).unwrap();
    let softmax = g.softmax("softmax", x).unwrap();
    let norm = g.layer_norm("norm", x, [3], 1e-5, None, None).unwrap();
    let sum = g.reduce_sum("sum", x, [1], false).unwrap();
    let relu = g.relu("relu", x).unwrap();
    for y in [softmax, norm, sum, relu] {
        g.set_output(y).unwrap();
    }
    let inf = f32::INFINITY;
    let values = vec![
        1000.,
        999.,
        -1000.,
        f32::NAN,
        0.,
        -0.,
        inf,
        2.,
        -1.,
        -inf,
        -inf,
        -inf,
    ];
    check_forms("special values", &g, &[input(&[4, 3], values)], &[None]);
}

// verifies: REQ-CUBECL-016
#[test]
fn runtime_layer_norm_vectors_match_compile_time_kernels_for_aligned_and_unaligned_widths() {
    // Aligned widths with whole groups of sixteen, a short tail and only a
    // tail; unaligned widths take the scalar kernel.
    for width in [4, 12, 36, 64, 512, 768, 37, 770] {
        for rows in [1, 3, 64, 65] {
            let mut g = Graph::new("vectors");
            let x = g.input("x", ty(&[rows, width])).unwrap();
            // Scale and bias as inputs keep the width a runtime argument.
            let scale = g.input("scale", ty(&[width])).unwrap();
            let bias = g.input("bias", ty(&[width])).unwrap();
            for (name, s, b) in [
                ("plain", None, None),
                ("scaled", Some(scale), None),
                ("affine", Some(scale), Some(bias)),
            ] {
                let y = g.layer_norm(name, x, [width], 1e-5, s, b).unwrap();
                g.set_output(y).unwrap();
            }
            let case = format!("layer_norm {rows}x{width}");
            check_forms(&case, &g, &inputs_for(&g, rows + width), &[None]);
            let count = rows * width;
            let values = (0..count)
                .map(|i| ((i * 7919) % 1009) as f32 * 0.0123 + 1000.0 * (i % 3) as f32)
                .collect();
            let inputs = [
                input(&[rows, width], values),
                input(&[width], data(width, 5)),
                input(&[width], data(width, 9)),
            ];
            check_forms(&format!("{case}, mixed"), &g, &inputs, &[None]);
            // Every row is written: a call on other inputs first leaves
            // different values in the output buffers.
            let mut runtime =
                CubeClSession::prepare_with_runtime_sizes(&g, &EmitOptions::new(), 0, None)
                    .unwrap();
            let mut fixed = CubeClSession::prepare(&g, &EmitOptions::new(), 0).unwrap();
            runtime.execute(&inputs_for(&g, 17)).unwrap();
            assert_same_bits(
                &runtime.execute(&inputs).unwrap(),
                &fixed.execute(&inputs).unwrap(),
                &format!("{case}, second call"),
            );
            let vector = if width % 4 == 0 { 4 } else { 1 };
            assert!(
                runtime
                    .kernel_variants()
                    .iter()
                    .any(|v| v.contains(&format!("layer_norm vector={vector} "))),
                "{case}: {:?}",
                runtime.kernel_variants()
            );
        }
    }
}

/// Transformer envelope with symbolic batch and sequence size.
fn runtime_transformer() -> g0_ir::RuntimeGraph {
    let graph = transformer_block(101, 103, 8, 2);
    runtime_model(&graph, &[(101, "B"), (103, "S")], r#"{"B":{},"S":{}}"#)
}

/// 70 distinct (B, S) pairs, starting with the single-token shapes.
fn shapes(batches: std::ops::RangeInclusive<usize>) -> Vec<(usize, usize)> {
    let mut shapes: Vec<_> = batches
        .flat_map(|b| (1..=14).map(move |s| (b, s)))
        .collect();
    shapes.sort_by_key(|&(b, s)| (s != 1, b + s));
    shapes
}

// verifies: REQ-CUBECL-016
#[test]
fn runtime_session_kernel_variants_do_not_grow_with_new_shapes() {
    let model = runtime_transformer();
    let mut session = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0).unwrap();
    let mut reference = g0_ir::RuntimeSession::new(model.clone());
    let (mut counts, mut dispatches) = (Vec::new(), 0);
    let first = shapes(1..=5);
    let second = shapes(6..=10);
    assert_eq!((first.len(), second.len()), (70, 70));
    for &(b, s) in first.iter().chain(&second) {
        let inputs = [input(&[b, s, 8], data(b * s * 8, b * 3 + s))];
        let before = session.stats().dispatches;
        let actual = session.execute(&inputs).unwrap();
        assert_close(&actual, &reference.execute(&inputs).unwrap());
        dispatches = dispatches.max(session.stats().dispatches - before);
        counts.push(session.kernel_variants());
    }
    assert_eq!(session.stats().preparations, 140);
    // Variants depend on the operations, fusion and the row and batch split
    // choices of MatMul, at most four per dispatch. They are complete after
    // ten shapes and do not grow over 130 more.
    assert!(counts[139] <= 4 * dispatches, "{counts:?}");
    assert!(counts[9..].iter().all(|&c| c == counts[9]), "{counts:?}");
    // Counter-check: compile-time kernels add variants for every new shape.
    let mut fixed = std::collections::BTreeSet::new();
    for &(b, s) in &first[..10] {
        let graph = model.specialize(&[vec![b, s, 8]]).unwrap();
        let concrete = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
        fixed.extend(concrete.kernel_variants());
    }
    assert!(
        fixed.len() > 3 * counts[9],
        "{} fixed variants",
        fixed.len()
    );
}

/// Number of kernels CubeCL has compiled in this process, from its log.
fn compiled_kernels(log: &std::path::Path) -> usize {
    std::fs::read_to_string(log)
        .unwrap_or_default()
        .matches("[START_KERNEL_COMPILATION]")
        .count()
}

/// Does its work only in the child process that the test below starts with a
/// compilation log; elsewhere it returns at once.
// clarifies: REQ-CUBECL-016
#[test]
fn compile_count_child() {
    let Some(log) = std::env::var_os("G0_IR_COMPILE_COUNT").map(std::path::PathBuf::from) else {
        return;
    };
    let model = runtime_transformer();
    let mut session = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0).unwrap();
    let run = |session: &mut CubeClRuntimeSession, (b, s): (usize, usize)| {
        session
            .execute(&[input(&[b, s, 8], data(b * s * 8, b + s))])
            .unwrap();
    };
    let (first, second) = (shapes(1..=5), shapes(6..=10));
    for &shape in &first[..10] {
        run(&mut session, shape);
    }
    let warm = compiled_kernels(&log);
    assert!(warm > 0, "the compilation log is empty");
    for &shape in first[10..].iter().chain(&second) {
        run(&mut session, shape);
    }
    assert_eq!(compiled_kernels(&log), warm, "new shapes compiled kernels");
    // Counter-check: one concrete session of a new shape compiles kernels.
    let graph = model.specialize(&[vec![11, 15, 8]]).unwrap();
    let mut concrete = CubeClSession::prepare(&graph, &EmitOptions::new(), 0).unwrap();
    concrete
        .execute(&[input(&[11, 15, 8], data(11 * 15 * 8, 1))])
        .unwrap();
    assert!(compiled_kernels(&log) > warm);
    println!("compiled kernels: {warm}");
}

// verifies: REQ-CUBECL-016
#[test]
fn runtime_session_compiles_no_kernels_for_new_shapes() {
    let log = std::env::temp_dir().join(format!("g0-cubecl-compile-{}.log", std::process::id()));
    let _ = std::fs::remove_file(&log);
    let output = std::process::Command::new(std::env::current_exe().unwrap())
        .args(["--exact", "compile_count_child", "--nocapture"])
        .env("CUBECL_DEBUG_LOG", &log)
        .env("G0_IR_COMPILE_COUNT", &log)
        .output()
        .unwrap();
    let _ = std::fs::remove_file(&log);
    let stdout = String::from_utf8_lossy(&output.stdout);
    assert!(
        output.status.success() && stdout.contains("compiled kernels:"),
        "{stdout}\n{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

// verifies: REQ-CUBECL-016
#[test]
fn runtime_widths_without_constant_operands_keep_their_kernel_variants() {
    // Softmax and LayerNorm over the symbolic last axis S.
    let mut g = Graph::new("widths");
    let x = g.input("x", ty(&[101, 103])).unwrap();
    let norm = g.layer_norm("norm", x, [103], 1e-5, None, None).unwrap();
    let y = g.softmax("softmax", norm).unwrap();
    g.set_output(y).unwrap();
    let model = runtime_model(&g, &[(101, "B"), (103, "S")], r#"{"B":{},"S":{}}"#);
    let node = model.specialize(&[vec![2, 5]]).unwrap();
    assert!(node.nodes.iter().any(
        |n| n.attributes.get("normalized_shape") == Some(&g0_ir::AttributeValue::Ints(vec![5]))
    ));
    let mut session = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0).unwrap();
    let mut reference = g0_ir::RuntimeSession::new(model);
    let mut counts = Vec::new();
    for (b, s) in [(2, 5), (1, 1), (3, 17), (4, 64), (2, 1031), (5, 3)] {
        let inputs = [input(&[b, s], data(b * s, s))];
        assert_close(
            &session.execute(&inputs).unwrap(),
            &reference.execute(&inputs).unwrap(),
        );
        counts.push(session.kernel_variants());
    }
    // Softmax and the scalar LayerNorm, then the vector LayerNorm from the
    // first width that is a multiple of four; later widths add nothing.
    assert_eq!(counts, [2, 2, 2, 3, 3, 3]);
    for (b, s) in [(1, 8), (7, 9), (3, 768), (2, 770)] {
        let inputs = [input(&[b, s], data(b * s, s))];
        session.execute(&inputs).unwrap();
        assert_eq!(session.kernel_variants(), 3, "{b}x{s}");
    }
}

/// ONNX `Relu` as the ONNX importer writes it: `Where(Less(x, 0), 0, x)`,
/// which keeps NaN.
fn onnx_relu(g: &mut Graph, name: &str, x: ValueId) -> ValueId {
    let zero = g
        .constant_f32(format!("{name}.zero"), ty(&[]), vec![0.0])
        .unwrap();
    let negative = g
        .compare(format!("{name}.negative"), g0_ir::Operation::Less, x, zero)
        .unwrap();
    g.where_select(name, negative, zero, x).unwrap()
}

/// Equal values, equal infinities and NaN where the reference has NaN.
fn assert_special_close(actual: &[RuntimeTensor], expected: &[RuntimeTensor]) {
    assert_eq!(actual.len(), expected.len());
    for (a, e) in actual.iter().zip(expected) {
        assert_eq!((&a.dtype, &a.shape), (&e.dtype, &e.shape));
        for (&a, &e) in a
            .value
            .as_f32()
            .unwrap()
            .iter()
            .zip(e.value.as_f32().unwrap())
        {
            let close = if e.is_nan() {
                a.is_nan()
            } else if e.is_infinite() {
                a == e
            } else {
                (a - e).abs() <= 1e-4 + 1e-4 * e.abs()
            };
            assert!(close, "{a} != {e}");
        }
    }
}

fn reference_outputs(graph: &Graph, inputs: &[RuntimeTensor]) -> Vec<RuntimeTensor> {
    let executor = ReferenceExecutor::new(graph.clone()).unwrap();
    let values: Vec<_> = inputs.iter().map(|t| t.value.clone()).collect();
    executor
        .execute_typed_outputs_positional(&values)
        .unwrap()
        .into_iter()
        .zip(&graph.outputs)
        .map(|(value, id)| RuntimeTensor {
            dtype: DType::Float32,
            shape: graph.values[id.0].tensor.shape.clone(),
            value,
        })
        .collect()
}

/// Dense layer followed by the ONNX ReLU and, as a second output, the G0-IR
/// ReLU of the same sum.
fn onnx_relu_graph(batch: usize) -> Graph {
    onnx_relu_dense(batch, true)
}

/// Without the second output the sum has one use, as in a fusable
/// MatMul, Add and ReLU chain.
fn onnx_relu_dense(batch: usize, zeroed: bool) -> Graph {
    let mut g = Graph::new("onnx_relu");
    let x = g.input("x", ty(&[batch, 3, 8])).unwrap();
    let w = g.constant_f32("w", ty(&[8, 8]), data(64, 3)).unwrap();
    let b = g.constant_f32("b", ty(&[8]), data(8, 5)).unwrap();
    let product = g.matmul("product", x, w).unwrap();
    let sum = g.add("sum", product, b).unwrap();
    let kept = onnx_relu(&mut g, "kept", sum);
    g.set_output(kept).unwrap();
    if zeroed {
        let zeroed = g.relu("zeroed", sum).unwrap();
        g.set_output(zeroed).unwrap();
    }
    g
}

fn special_inputs(batch: usize) -> Vec<RuntimeTensor> {
    let mut values = data(batch * 24, batch);
    for (i, special) in [f32::NAN, f32::INFINITY, f32::NEG_INFINITY, -0.0]
        .into_iter()
        .enumerate()
    {
        values[i * 5] = special;
    }
    vec![input(&[batch, 3, 8], values)]
}

// verifies: REQ-CUBECL-002
// verifies: REQ-CUBECL-018
#[test]
fn onnx_relu_pattern_keeps_nan_in_concrete_and_runtime_sessions() {
    let g = onnx_relu_graph(2);
    let inputs = special_inputs(2);
    let expected = reference_outputs(&g, &inputs);
    // The reference keeps NaN for the ONNX form and maps it to zero for ReLU.
    let kept = expected[0].value.as_f32().unwrap();
    let zeroed = expected[1].value.as_f32().unwrap();
    assert!(kept.iter().any(|v| v.is_nan()));
    assert!(zeroed.iter().all(|v| !v.is_nan()));
    for no_optimize in [false, true] {
        let options = EmitOptions::new().with_no_optimize(no_optimize);
        let plan = prepare_graph(&g, no_optimize).unwrap();
        assert!(plan.graph().nodes.iter().all(|node| !matches!(
            node.operation,
            g0_ir::Operation::Less | g0_ir::Operation::Where
        )));
        let mut session = CubeClSession::prepare(&g, &options, 0).unwrap();
        for _ in 0..2 {
            assert_special_close(&session.execute(&inputs).unwrap(), &expected);
        }
        // The NaN-preserving ReLU does not fuse into the MatMul.
        assert!(session
            .kernel_variants()
            .iter()
            .any(|variant| variant == "relu nan"));
        let mut runtime = CubeClSession::prepare_with_runtime_sizes(&g, &options, 0, None).unwrap();
        assert_special_close(&runtime.execute(&inputs).unwrap(), &expected);
    }
    // A single-use chain would fuse a G0-IR ReLU; the NaN-preserving one stays apart.
    let single = onnx_relu_dense(2, false);
    let expected = reference_outputs(&single, &inputs);
    let mut session = CubeClSession::prepare(&single, &EmitOptions::new(), 0).unwrap();
    assert_special_close(&session.execute(&inputs).unwrap(), &expected);
    let model = runtime_model(&onnx_relu_graph(101), &[(101, "B")], r#"{"B":{}}"#);
    let mut session = CubeClRuntimeSession::new(model, &EmitOptions::new(), 0).unwrap();
    for batch in [2, 5, 2] {
        let inputs = special_inputs(batch);
        let expected = reference_outputs(&onnx_relu_graph(batch), &inputs);
        assert_special_close(&session.execute(&inputs).unwrap(), &expected);
    }
}

// verifies: REQ-CUBECL-002
#[test]
fn less_and_where_outside_the_onnx_relu_pattern_are_rejected() {
    type Build = fn(&mut Graph, ValueId) -> Vec<ValueId>;
    let cases: [(&str, Build); 7] = [
        ("swapped branches", |g, x| {
            let zero = g.constant_f32("zero", ty(&[]), vec![0.0]).unwrap();
            let c = g.compare("c", g0_ir::Operation::Less, x, zero).unwrap();
            vec![g.where_select("y", c, x, zero).unwrap()]
        }),
        ("nonzero constant", |g, x| {
            let one = g.constant_f32("one", ty(&[]), vec![1.0]).unwrap();
            let c = g.compare("c", g0_ir::Operation::Less, x, one).unwrap();
            vec![g.where_select("y", c, one, x).unwrap()]
        }),
        ("negative zero", |g, x| {
            let zero = g.constant_f32("zero", ty(&[]), vec![-0.0]).unwrap();
            let c = g.compare("c", g0_ir::Operation::Less, x, zero).unwrap();
            vec![g.where_select("y", c, zero, x).unwrap()]
        }),
        ("other operand", |g, x| {
            let zero = g.constant_f32("zero", ty(&[]), vec![0.0]).unwrap();
            let other = g.relu("other", x).unwrap();
            let c = g.compare("c", g0_ir::Operation::Less, x, zero).unwrap();
            vec![g.where_select("y", c, zero, other).unwrap()]
        }),
        ("condition used twice", |g, x| {
            let zero = g.constant_f32("zero", ty(&[]), vec![0.0]).unwrap();
            let c = g.compare("c", g0_ir::Operation::Less, x, zero).unwrap();
            let y = g.where_select("y", c, zero, x).unwrap();
            let z = g.where_select("z", c, zero, x).unwrap();
            vec![y, z]
        }),
        ("greater", |g, x| {
            let zero = g.constant_f32("zero", ty(&[]), vec![0.0]).unwrap();
            let c = g.compare("c", g0_ir::Operation::Greater, x, zero).unwrap();
            vec![g.where_select("y", c, x, zero).unwrap()]
        }),
        ("broadcast zero", |g, x| {
            let zero = g.constant_f32("zero", ty(&[8]), vec![0.0; 8]).unwrap();
            let c = g.compare("c", g0_ir::Operation::Less, x, zero).unwrap();
            vec![g.where_select("y", c, zero, x).unwrap()]
        }),
    ];
    for (name, build) in cases {
        let mut g = Graph::new("pattern");
        let x = g.input("x", ty(&[2, 3, 8])).unwrap();
        for y in build(&mut g, x) {
            g.set_output(y).unwrap();
        }
        for no_optimize in [false, true] {
            let error = prepare_graph(&g, no_optimize).err();
            let expected = |error: &Option<BackendError>| {
                format!("{error:?}").contains("NaN-preserving ReLU")
                    || matches!(
                        error,
                        Some(BackendError::UnsupportedOperation {
                            operation: g0_ir::Operation::Greater,
                            ..
                        })
                    )
            };
            assert!(expected(&error), "{name}: {error:?}");
        }
        let model = runtime_model(&g, &[(2, "B")], r#"{"B":{}}"#);
        let error = g0_ir_cubecl::check_runtime_model(&model).err();
        assert!(
            format!("{error:?}").contains("NaN-preserving ReLU") || name == "greater",
            "{name}: {error:?}"
        );
    }
    // A bool value outside the form stays outside the profile.
    let mut g = Graph::new("bool_input");
    let x = g.input("x", ty(&[4])).unwrap();
    g.input("flag", TensorType::new(DType::Bool, vec![4]))
        .unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    let error = prepare_graph(&g, true).err();
    assert!(format!("{error:?}").contains("bool value"), "{error:?}");
    // A bool input or output stays outside the profile.
    let mut g = Graph::new("bool_output");
    let x = g.input("x", ty(&[4])).unwrap();
    let zero = g.constant_f32("zero", ty(&[]), vec![0.0]).unwrap();
    let c = g.compare("c", g0_ir::Operation::Less, x, zero).unwrap();
    let y = g.where_select("y", c, zero, x).unwrap();
    g.set_output(y).unwrap();
    g.set_output(c).unwrap();
    assert!(prepare_graph(&g, false).is_err());
}

/// The block of REQ-CUBECL-013 with symbolic B and S, imported from ONNX and
/// converted from a PyTorch template, with the same weights.
/// The same block as a hand-built ONNX graph, as `torch.onnx.export` writes
/// it (Shape, Gather, Unsqueeze and Concat for the head reshapes) and as a
/// PyTorch template.
fn imported_transformers() -> [(&'static str, g0_ir::RuntimeGraph); 3] {
    [
        (
            "onnx",
            g0_ir::RuntimeGraph::from_json(include_str!("fixtures/transformer-onnx.json")).unwrap(),
        ),
        (
            "torch-onnx",
            g0_ir::RuntimeGraph::from_json(include_str!("fixtures/transformer-torch-onnx.json"))
                .unwrap(),
        ),
        (
            "pytorch",
            g0_ir::RuntimeGraph::from_template(include_str!("fixtures/transformer-pytorch.json"))
                .unwrap(),
        ),
    ]
}

/// Ten calls in mixed order over eight distinct (B, S), with returning and
/// repeated shapes.
const MIXED_SHAPES: [(usize, usize); 12] = [
    (1, 3),
    (4, 7),
    (2, 1),
    (1, 3),
    (3, 5),
    (4, 7),
    (1, 1),
    (6, 2),
    (6, 2),
    (2, 9),
    (5, 4),
    (3, 5),
];

// verifies: REQ-CUBECL-018
#[test]
fn imported_dynamic_transformers_match_reference_for_mixed_shapes() {
    let distinct: std::collections::BTreeSet<_> = MIXED_SHAPES.iter().collect();
    assert_eq!(distinct.len(), 8);
    let mut results = Vec::new();
    for (name, model) in imported_transformers() {
        let mut session = CubeClRuntimeSession::new(model.clone(), &EmitOptions::new(), 0).unwrap();
        let mut reference = g0_ir::RuntimeSession::new(model);
        let mut outputs = Vec::new();
        for (call, &(b, s)) in MIXED_SHAPES.iter().enumerate() {
            let inputs = [input(&[b, s, 8], data(b * s * 8, call))];
            let before = session.stats();
            let actual = session.execute(&inputs).unwrap();
            assert_close(&actual, &reference.execute(&inputs).unwrap());
            assert_eq!(actual[0].shape, [b, s, 8], "{name}");
            let after = session.stats();
            // Only the input travels to the device and only the output returns.
            assert_eq!(after.input_uploads - before.input_uploads, 1, "{name}");
            assert_eq!(
                after.input_upload_bytes - before.input_upload_bytes,
                b * s * 32
            );
            assert_eq!(after.output_reads - before.output_reads, 1, "{name}");
            assert_eq!(
                after.output_read_bytes - before.output_read_bytes,
                b * s * 32
            );
            outputs.push(actual);
        }
        let stats = session.stats();
        assert_eq!(stats.preparations, 8, "{name}");
        assert_eq!(stats.cached_plans, 8, "{name}");
        // The weights are uploaded with the first shape and shared by all plans.
        assert_eq!(stats.invocations, MIXED_SHAPES.len());
        results.push((name, stats.constant_uploads, outputs));
    }
    // All imports compute the same block.
    for (name, _, outputs) in &results[1..] {
        assert_eq!(outputs.len(), results[0].2.len(), "{name}");
        for (a, b) in results[0].2.iter().zip(outputs) {
            assert_close(a, b);
        }
    }
}

// verifies: REQ-CUBECL-018
#[test]
fn imported_transformers_upload_weights_once_and_reuse_plans() {
    for (name, model) in imported_transformers() {
        let mut session = CubeClRuntimeSession::new(model, &EmitOptions::new(), 0).unwrap();
        let mut uploads = None;
        let mut per_shape = std::collections::BTreeMap::new();
        for (call, &(b, s)) in MIXED_SHAPES.iter().enumerate() {
            let before = session.stats();
            session
                .execute(&[input(&[b, s, 8], data(b * s * 8, call))])
                .unwrap();
            let after = session.stats();
            assert_eq!(
                *uploads.get_or_insert((after.constant_uploads, after.constant_bytes)),
                (after.constant_uploads, after.constant_bytes),
                "{name}"
            );
            let prepared = after.preparations - before.preparations;
            let dispatches = after.dispatches - before.dispatches;
            // A returning shape reuses its plan and dispatches as before.
            match per_shape.get(&(b, s)) {
                None => assert_eq!(prepared, 1, "{name} {b}x{s}"),
                Some(&previous) => {
                    assert_eq!(prepared, 0, "{name} {b}x{s}");
                    assert_eq!(dispatches, previous, "{name} {b}x{s}");
                }
            }
            per_shape.insert((b, s), dispatches);
        }
        // PyTorch weights reach the plan as folded transposes; they are
        // shared like model constants and uploaded once. Equal constants,
        // such as the LayerNorm defaults, share one copy; the weight
        // matrices alone take this many bytes.
        let weights: usize = 4 * (4 * 8 * 8 + 2 * 8 * 16);
        let stats = session.stats();
        assert!(stats.constant_bytes >= weights, "{name}: {stats:?}");
        assert_eq!(stats.constant_uploads, uploads.unwrap().0, "{name}");
        // Twelve more shapes evict plans; the shared constants stay.
        for b in 1..=12 {
            session
                .execute(&[input(&[b, 11, 8], data(b * 88, b))])
                .unwrap();
        }
        let after = session.stats();
        assert_eq!(after.cached_plans, 8, "{name}");
        assert_eq!(
            (after.constant_uploads, after.constant_bytes),
            (stats.constant_uploads, stats.constant_bytes),
            "{name}"
        );
    }
}
