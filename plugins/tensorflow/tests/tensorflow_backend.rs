//! CPU execution of generated modules against the live Rust reference executor.

use std::fmt::Write;
use std::path::PathBuf;
use std::process::Command;

use g0_ir::conformance::{self, Corpus};
use g0_ir::{
    AttributeValue, Backend, BackendOutput, DType, EmitOptions, FileWeightResolver, Graph,
    ReferenceExecutor, TensorType, TensorValue, WeightPackageBuilder, WeightStorageDType,
};
use g0_ir_tensorflow::{emit, TensorFlowBackend};

fn root() -> PathBuf {
    if std::env::var_os("TEST_SRCDIR").is_some() {
        PathBuf::from(".")
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    }
}

fn python() -> Option<PathBuf> {
    let path = std::env::var_os("G0_IR_BACKEND_ROOT")
        .map(PathBuf::from)
        .unwrap_or_else(root)
        .join("plugins/tensorflow/.venv/bin/python");
    if path.exists() {
        return Some(path);
    }
    assert!(
        std::env::var_os("G0_IR_REQUIRE_BACKENDS").is_none(),
        "TensorFlow environment required at {}",
        path.display()
    );
    eprintln!("skipping: plugins/tensorflow/.venv is not available");
    None
}

fn corpus() -> Corpus {
    Corpus::load(root().join("crates/g0-ir/tests/fixtures/conformance")).unwrap()
}

#[test]
fn tensorflow_profile_matches_the_emitter() {
    let reports = corpus().check_backend(&TensorFlowBackend).unwrap();
    assert_eq!(
        conformance::accepted(&reports),
        [
            "dense_relu_softmax",
            "dense_tanh_sigmoid",
            "dense_linear",
            "standalone_activation",
            "conv_relu_pool_dense",
            "conv_stride2_no_activation",
            "maxpool_padded_overlapping",
            "conv_without_bias",
            "reshape_to_rank4",
            "elementwise_sub_mul_div",
            "residual_gelu_layernorm",
            "gelu_exact_layernorm_plain",
            "attention_block",
            "gather_embedding",
            "expand_matmul_weights",
            "unsupported_exp",
            "unsupported_reduce_mean",
            "unsupported_conv_groups",
            "unsupported_conv_dilation",
            "unsupported_asymmetric_pads",
            "unsupported_int64_add",
            "unsupported_softmax_axis",
            "unsupported_average_pool",
        ],
        "{reports:?}"
    );
}

#[test]
fn incomplete_or_duplicate_inputs_are_rejected() {
    let mut g = Graph::new("signature");
    let x = g.input("x", tensor(&[2])).unwrap();
    assert!(emit(&g).is_err());
    g.set_output(x).unwrap();
    assert!(emit(&g).is_ok());
    g.inputs.push(x);
    assert!(emit(&g).is_err());
    g.inputs.clear();
    assert!(emit(&g).is_err());
}

// clarifies: REQ-TF-001
#[test]
fn stateful_graphs_are_rejected() {
    let mut g = Graph::new("stateful");
    let x = g.input("x", tensor(&[1])).unwrap();
    g.set_output(x).unwrap();
    g.state.push(g0_ir::StatePair::new(0, 0).with_depth(2));
    assert!(emit(&g).unwrap_err().to_string().contains("stateful"));
}

// clarifies: REQ-WGT-004
// clarifies: REQ-WGT-005
#[test]
fn external_weights_are_checked_before_emission() {
    let dir = std::env::temp_dir().join(format!("g0_ir_tf_corrupt_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("weights.girw");
    let mut package = WeightPackageBuilder::new();
    package
        .add(
            "w",
            WeightStorageDType::Float32,
            1,
            2.0f32.to_le_bytes().to_vec(),
        )
        .unwrap();
    let mut reference = package.write_to(&path).unwrap().remove(0);
    reference.package = "weights.girw".into();
    let offset = reference.offset as usize;
    let mut g = Graph::new("external");
    let w = g.constant_external("w", tensor(&[1]), reference).unwrap();
    g.set_output(w).unwrap();
    let options = EmitOptions::new().with_weights_dir(&dir);
    let bytes = std::fs::read(&path).unwrap();
    let BackendOutput::Text(code) = TensorFlowBackend.emit(&g, &options).unwrap() else {
        panic!()
    };
    assert!(!code.contains("_read_weights"));
    for index in [0, 32, offset] {
        let mut corrupt = bytes.clone();
        corrupt[index] ^= 1;
        std::fs::write(&path, corrupt).unwrap();
        assert!(TensorFlowBackend.emit(&g, &options).is_err());
    }
    std::fs::remove_dir_all(dir).unwrap();
}

#[test]
fn invalid_groups_and_pool_options_are_rejected_before_execution() {
    let mut g = Graph::new("invalid_groups");
    let x = g.input("x", tensor(&[1, 2, 4, 4])).unwrap();
    let w = g.input("w", tensor(&[3, 1, 2, 2])).unwrap();
    let y = g
        .conv2d("conv", x, w, None, [1, 1], [0; 4], [1, 1], 2)
        .unwrap();
    g.set_output(y).unwrap();
    assert!(emit(&g)
        .unwrap_err()
        .to_string()
        .contains("divisible by groups"));
    g.nodes
        .last_mut()
        .unwrap()
        .attributes
        .insert("groups".into(), AttributeValue::Int(0));
    assert!(emit(&g).unwrap_err().to_string().contains("groups"));

    let mut g = Graph::new("invalid_pool");
    let x = g.input("x", tensor(&[1, 1, 4, 4])).unwrap();
    let y = g.average_pool2d("avg", x, [2, 2], [1, 1], [0; 4]).unwrap();
    g.nodes
        .last_mut()
        .unwrap()
        .attributes
        .insert("count_include_pad".into(), AttributeValue::Int(1));
    g.set_output(y).unwrap();
    assert!(emit(&g)
        .unwrap_err()
        .to_string()
        .contains("count_include_pad"));
}

const RUNNER: &str = r#"
import tempfile
import numpy as np
import tensorflow as tf
tf.config.set_visible_devices([], "GPU")
print("TensorFlow", tf.__version__, tf.config.get_visible_devices())
inf = float("inf")  # Rust prints empty max-pooling windows as -inf.
import_graph = False

def round_trip(model, inputs, count):
    with tempfile.TemporaryDirectory() as path:
        model.export(path)
        loaded = tf.saved_model.load(path)
        serve = loaded.signatures["serving_default"]
        outputs = serve(**{f"input_{i}": x for i, x in enumerate(inputs)})
        assert len(outputs) == count
        if import_graph:
            import json
            from tensorflow_to_g0_ir import export_saved_model
            print("imported", json.dumps(export_saved_model(path), allow_nan=False))
        return [outputs[f"output_{i}"] for i in range(count)]

def check(name, actual, shape, dtype, reference):
    assert actual.dtype == dtype, (name, actual.dtype)
    assert actual.shape.as_list() == shape, (name, actual.shape, shape)
    result = actual.numpy().reshape(-1)
    expected = np.asarray(reference, dtype=dtype.as_numpy_dtype)
    if dtype.is_integer:
        np.testing.assert_array_equal(result, expected, err_msg=name)
        return
    np.testing.assert_allclose(result, expected, atol=1e-5, rtol=0, equal_nan=False, err_msg=name)
    finite = np.isfinite(expected)
    print(name, "max abs error", np.max(np.abs(result[finite] - expected[finite]), initial=0))
"#;

fn run(python: PathBuf, script: String) -> String {
    // The full corpus exceeds command line limits on some platforms.
    let path = std::env::temp_dir().join(format!(
        "g0_ir_tf_{}_{}.py",
        std::process::id(),
        std::thread::current().name().unwrap()
    ));
    std::fs::write(&path, script).unwrap();
    let plugin = python
        .parent()
        .unwrap()
        .join("../..")
        .canonicalize()
        .unwrap();
    let result = Command::new(python)
        .arg(&path)
        .env("PYTHONPATH", plugin)
        .output()
        .unwrap();
    std::fs::remove_file(path).unwrap();
    let stdout = String::from_utf8(result.stdout).unwrap();
    for line in stdout
        .lines()
        .filter(|s| !s.starts_with("tensor ") && !s.starts_with("imported "))
    {
        println!("{line}");
    }
    assert!(
        result.status.success(),
        "{}",
        String::from_utf8_lossy(&result.stderr)
    );
    stdout
}

fn literal(value: &TensorValue) -> String {
    match value {
        TensorValue::F32(data) => format!("{data:?}"),
        TensorValue::I64(data) => format!("{data:?}"),
        _ => panic!("unexpected test dtype"),
    }
}

fn compare(
    script: &mut String,
    graph: &Graph,
    inputs: &[TensorValue],
    executor: ReferenceExecutor,
) {
    let expected = executor.execute_typed_outputs_positional(inputs).unwrap();
    script.push_str("model = Model()\ninputs = [\n");
    for (id, value) in graph.inputs.iter().zip(inputs) {
        writeln!(
            script,
            "    tf.constant({}, tf.{}, shape={:?}),",
            literal(value),
            graph.values[id.0].tensor.dtype.as_str(),
            graph.values[id.0].tensor.shape
        )
        .unwrap();
    }
    script.push_str("]\noutputs = tf.nest.flatten(model(*inputs))\n");
    writeln!(script, "assert len(outputs) == {}", expected.len()).unwrap();
    script.push_str("restored = round_trip(model, inputs, len(outputs))\n");
    for (i, (id, value)) in graph.outputs.iter().zip(expected).enumerate() {
        let v = &graph.values[id.0];
        writeln!(
            script,
            "for label, tensors in [('direct', outputs), ('saved', restored)]:\n    check(label + ' ' + {:?}, tensors[{i}], {:?}, tf.{}, {})",
            format!("{}[{}]", graph.name, i),
            v.tensor.shape,
            v.tensor.dtype.as_str(),
            literal(&value)
        )
        .unwrap();
    }
}

#[test]
fn corpus_matches_rust_and_manifest() {
    let Some(python) = python() else { return };
    let corpus = corpus();
    let reports = corpus.check_backend(&TensorFlowBackend).unwrap();
    let mut script = String::from(RUNNER);
    script.push_str("import_graph = True\n");
    let accepted = conformance::accepted(&reports);
    let mut ordered_inputs = Vec::new();
    for name in &accepted {
        let case = corpus.case(name).unwrap();
        let graph = &case.graph;
        let inputs = graph
            .inputs
            .iter()
            .map(|id| {
                let name = graph.values[id.0].name.as_ref().unwrap();
                case.inputs
                    .iter()
                    .find(|(n, _)| n == name)
                    .unwrap()
                    .1
                    .clone()
            })
            .collect::<Vec<_>>();
        script.push_str(&emit(graph).unwrap());
        compare(
            &mut script,
            graph,
            &inputs,
            ReferenceExecutor::new(graph.clone()).unwrap(),
        );
        ordered_inputs.push(inputs);
        script.push_str("for t in outputs:\n    print('tensor', t.dtype.name, *t.shape, '|', *t.numpy().reshape(-1).tolist())\n");
    }
    let stdout = run(python, script);
    let mut imports = stdout.lines().filter_map(|s| s.strip_prefix("imported "));
    let mut tensors = stdout
        .lines()
        .filter_map(|line| line.strip_prefix("tensor "))
        .map(|line| {
            let (shape, data) = line.split_once('|').unwrap();
            let (dtype, shape) = shape.split_once(' ').unwrap();
            let dims = shape
                .split_whitespace()
                .map(|x| x.parse().unwrap())
                .collect();
            let values = data.split_whitespace();
            let tensor = match dtype {
                "float32" => TensorValue::F32(values.map(|x| x.parse().unwrap()).collect()),
                "int32" | "int64" => TensorValue::I64(values.map(|x| x.parse().unwrap()).collect()),
                _ => panic!("unexpected dtype {dtype}"),
            };
            (dims, tensor)
        });
    for (name, inputs) in accepted.into_iter().zip(ordered_inputs) {
        let case = corpus.case(name).unwrap();
        let actual: Vec<_> = tensors.by_ref().take(case.outputs.len()).collect();
        case.compare_typed("tensorflow", &actual, 0.).unwrap();
        let imported = g0_ir::serialization::json::from_json(imports.next().unwrap()).unwrap();
        let executor = ReferenceExecutor::new(imported).unwrap();
        let outputs = executor.execute_typed_outputs_positional(&inputs).unwrap();
        let restored: Vec<_> = executor
            .output_shapes()
            .into_iter()
            .map(|s| s.to_vec())
            .zip(outputs)
            .collect();
        case.compare_typed("tensorflow import", &restored, 0.)
            .unwrap();
        for ((shape, output), (expected_shape, expected)) in restored.iter().zip(actual) {
            assert_eq!(shape, &expected_shape, "{name}");
            if let TensorValue::I64(values) = expected {
                assert_eq!(output.as_i64().unwrap(), values, "{name}");
                continue;
            }
            let error = output
                .as_f32()
                .unwrap()
                .iter()
                .zip(expected.as_f32().unwrap())
                .map(|(a, b)| (a - b).abs())
                .fold(0.0f32, f32::max);
            println!("import {name} max abs error {error}");
            assert!(error <= 1e-5, "{name}: {error}");
        }
    }
    assert!(imports.next().is_none());
    assert!(tensors.next().is_none());
}

fn tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

#[test]
fn gather_and_reductions_match_rust() {
    let mut g = Graph::new("gather_and_reductions");
    let ids = g
        .input("ids", TensorType::new(DType::Int32, vec![2, 2]))
        .unwrap();
    let table = g
        .constant_f32("table", tensor(&[2, 3]), vec![1., 2., 4., 8., 16., 32.])
        .unwrap();
    let rows = g.gather("rows", table, ids, -1).unwrap();
    let sum = g.reduce_sum("sum", rows, [0, -1], false).unwrap();
    let mean = g.reduce_mean("mean", rows, [1, 2], true).unwrap();
    g.nodes.last_mut().unwrap().attributes.remove("keepdims");
    for output in [rows, sum, mean] {
        g.set_output(output).unwrap();
    }
    let mut script = String::from(RUNNER);
    script.push_str(&emit(&g).unwrap());
    let Some(python) = python() else { return };
    script.push_str("import_graph = True\n");
    compare(
        &mut script,
        &g,
        &[TensorValue::I64(vec![-3, 1, -1, 1])],
        ReferenceExecutor::new(g.clone()).unwrap(),
    );
    script.push_str(
        r#"
assert len(model.trainable_variables) == 1
for bad in [-4, 3]:
    try:
        model(tf.fill([2, 2], bad))
    except tf.errors.InvalidArgumentError:
        continue
    raise AssertionError(f"accepted invalid Gather index {bad}")
"#,
    );
    let stdout = run(python, script);
    let json = stdout
        .lines()
        .find_map(|s| s.strip_prefix("imported "))
        .unwrap();
    let imported = g0_ir::serialization::json::from_json(json).unwrap();
    let executor = ReferenceExecutor::new(imported).unwrap();
    for bad in [-4, 3] {
        assert!(executor
            .execute_typed_outputs_positional(&[TensorValue::I64(vec![bad; 4])])
            .is_err());
    }
}

#[test]
fn grouped_convolution_and_normalization_match_rust() {
    let Some(python) = python() else { return };
    let mut g = Graph::new("grouped_conv_norm");
    let x = g.input("x", tensor(&[1, 2, 3, 2])).unwrap();
    let w = g
        .constant_f32(
            "filter",
            tensor(&[4, 1, 2, 2]),
            (0..16).map(|i| (i as f32 - 7.) * 0.125).collect::<Vec<_>>(),
        )
        .unwrap();
    let b = g
        .constant_f32("bias", tensor(&[4]), vec![1., 0., -1., 2.])
        .unwrap();
    let conv = g
        .conv2d("conv", x, w, Some(b), [1, 2], [1, 1, 0, 1], [2, 1], 2)
        .unwrap();
    let scale = g
        .constant_f32("scale", tensor(&[4]), vec![1., -2., 0.5, 1.5])
        .unwrap();
    let offset = g
        .constant_f32("offset", tensor(&[4]), vec![0.1, 0.2, 0.3, 0.4])
        .unwrap();
    let mean = g
        .constant_f32("mean", tensor(&[4]), vec![1., 0.5, -0.5, 2.])
        .unwrap();
    let var = g
        .constant_f32("var", tensor(&[4]), vec![2., 1., 0.75, 4.])
        .unwrap();
    let batch = g
        .batch_norm2d("batch", conv, scale, offset, mean, var, 0.01)
        .unwrap();
    let gain = g
        .constant_f32("gain", tensor(&[2, 2]), vec![1., 2., 0.5, 0.25])
        .unwrap();
    let rms = g.rms_norm("rms", batch, [2, 2], 0.001, Some(gain)).unwrap();
    let layer = g
        .layer_norm("layer", batch, [2, 2], 0.001, None, None)
        .unwrap();
    for id in [conv, batch, rms, layer] {
        g.set_output(id).unwrap();
    }
    let mut script = String::from(RUNNER);
    script.push_str(&emit(&g).unwrap());
    let inputs = [TensorValue::F32(
        (0..12).map(|i| i as f32 * 0.5 - 2.).collect(),
    )];
    compare(
        &mut script,
        &g,
        &inputs,
        ReferenceExecutor::new(g.clone()).unwrap(),
    );
    script.push_str(
        r#"
assert len(model.trainable_variables) == 5  # filter, bias, scale, offset, gain
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(tf.square(model(*inputs)[2]))
gradients = tape.gradient(loss, model.trainable_variables)
assert all(g is not None and np.isfinite(g.numpy()).all() for g in gradients)
"#,
    );
    run(python, script);
}

#[test]
fn pooling_padding_and_fully_masked_attention_match_rust() {
    let Some(python) = python() else { return };
    let mut g = Graph::new("padding_and_mask");
    let x = g.input("x", tensor(&[1, 1, 2, 3])).unwrap();
    let pads = [2, 1, 0, 1];
    let max = g.max_pool2d("max", x, [2, 2], [1, 1], pads).unwrap();
    let avg = g
        .average_pool2d("exclude", x, [2, 2], [1, 1], pads)
        .unwrap();
    let padded = g
        .average_pool2d("include", x, [2, 2], [1, 1], pads)
        .unwrap();
    g.nodes
        .last_mut()
        .unwrap()
        .attributes
        .insert("count_include_pad".into(), AttributeValue::Bool(true));
    let masked = g.masked_softmax("masked", x, -2, -10.).unwrap();
    for id in [max, avg, padded, masked] {
        g.set_output(id).unwrap();
    }
    let mut script = String::from(RUNNER);
    script.push_str(&emit(&g).unwrap());
    let inputs = [TensorValue::F32(vec![-10., -1., -2., -10., -10., -3.])];
    compare(
        &mut script,
        &g,
        &inputs,
        ReferenceExecutor::new(g.clone()).unwrap(),
    );
    run(python, script);
}

#[test]
fn elementwise_broadcast_and_multiple_outputs_match_rust() {
    let Some(python) = python() else { return };
    let mut g = Graph::new("elementwise");
    let x = g.input("x", tensor(&[2, 3])).unwrap();
    let y = g.input("y", tensor(&[3])).unwrap();
    let abs = g.abs("abs", x).unwrap();
    let positive = g.add("positive", abs, y).unwrap();
    let results = [
        abs,
        g.neg("neg", x).unwrap(),
        g.sqrt("sqrt", positive).unwrap(),
        g.log("log", positive).unwrap(),
        g.erf("erf", x).unwrap(),
        g.sin("sin", x).unwrap(),
        g.cos("cos", x).unwrap(),
        g.pow("pow", positive, y).unwrap(),
        g.min("min", x, y).unwrap(),
        g.max("max", x, y).unwrap(),
        g.clip("clip", x, Some(-0.2), None).unwrap(),
        g.silu("silu", x).unwrap(),
        g.gelu("gelu", x).unwrap(),
        g.gelu_with_approximation("exact", x, "none").unwrap(),
    ];
    for id in results {
        g.set_output(id).unwrap();
    }
    let inputs = [
        TensorValue::F32(vec![-2., -0.1, 0., 0.3, 1., 2.]),
        TensorValue::F32(vec![0.5, 1., 2.]),
    ];
    let mut script = String::from(RUNNER);
    script.push_str(&emit(&g).unwrap());
    compare(
        &mut script,
        &g,
        &inputs,
        ReferenceExecutor::new(g.clone()).unwrap(),
    );
    script.push_str(
        r#"
for bad_input in [tf.zeros([1, 3]), tf.zeros([2, 3], tf.float64)]:
    try:
        model(bad_input, inputs[1])
    except (TypeError, ValueError):
        continue
    raise AssertionError("accepted incompatible TensorSpec")
"#,
    );
    run(python, script);
}

#[test]
fn external_dense_weights_match_rust_and_train() {
    let Some(python) = python() else { return };
    let dir = std::env::temp_dir().join(format!("g0_ir_tf_{}", std::process::id()));
    std::fs::create_dir_all(&dir).unwrap();
    let mut package = WeightPackageBuilder::new();
    let data: Vec<u8> = [1.0_f32, -2., 0.5, 1.]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect();
    package
        .add("weight", WeightStorageDType::Float32, 4, data)
        .unwrap();
    let filename = "dense's weights.girw";
    let mut weight = package.write_to(dir.join(filename)).unwrap().remove(0);
    weight.package = filename.into();

    let mut g = Graph::new("external");
    let x = g.input("x", tensor(&[1, 2])).unwrap();
    let w = g
        .constant_external("weight", tensor(&[2, 2]), weight)
        .unwrap();
    let wt = g.transpose("wt", w, [1, 0]).unwrap();
    let b = g.constant_f32("bias", tensor(&[2]), vec![1., -1.]).unwrap();
    let scale = g.constant_f32("scale", tensor(&[1]), vec![0.5]).unwrap();
    let linear = g.matmul("linear", x, wt).unwrap();
    let biased = g.add("biased", linear, b).unwrap();
    let output = g.mul("scaled", scale, biased).unwrap();
    g.set_output(output).unwrap();

    let options = EmitOptions::new().with_weights_dir(&dir);
    let BackendOutput::Text(code) = TensorFlowBackend.emit(&g, &options).unwrap() else {
        panic!()
    };
    let mut script = String::from(RUNNER);
    script.push_str(&code);
    let executor =
        ReferenceExecutor::new_with_resolver(g.clone(), FileWeightResolver::new(&dir)).unwrap();
    compare(&mut script, &g, &[TensorValue::F32(vec![1., 2.])], executor);
    script.push_str(r#"
assert len(model.trainable_variables) == 2
with tf.GradientTape() as tape:
    loss = tf.reduce_sum(tf.square(model(*inputs)))
for variable, gradient in zip(model.trainable_variables, tape.gradient(loss, model.trainable_variables)):
    variable.assign_sub(0.01 * gradient)
assert tf.reduce_sum(tf.square(model(*inputs))) < loss
"#);
    std::fs::remove_file(dir.join(filename)).unwrap();
    run(python, script);
    std::fs::remove_dir_all(dir).unwrap();
}
