//! `float64` end to end: inline and package constants, JSON, validation, the
//! reference executor, constant folding, and the generated Rust.

mod support;

use std::fs;
use std::process::Command;

use g0_ir::backends::rust;
use g0_ir::graph::{ExternalTensorData, TensorData};
use g0_ir::kernels::{self, Float};
use g0_ir::serialization::json;
use g0_ir::weights::{FileWeightResolver, WeightPackageBuilder};
use g0_ir::{
    optimize, DType, Graph, ReferenceExecutor, TensorType, TensorValue, ValidationError,
    WeightStorageDType,
};

fn f64_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float64, shape.to_vec())
}

fn doubles(value: TensorValue) -> Vec<f64> {
    match value {
        TensorValue::F64(values) => values,
        other => panic!("expected f64 output, got {other:?}"),
    }
}

fn run(graph: &Graph, inputs: &[TensorValue]) -> TensorValue {
    ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(inputs)
        .unwrap()
}

fn assert_close(actual: &[f64], expected: &[f64], tolerance: f64) {
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * e.abs().max(1.0),
            "element {index}: {a} vs {e}"
        );
    }
}

/// Compiles the emitted Rust (unoptimized and optimized) and returns the
/// printed results of `call`.
fn emitted_outputs(graph: &Graph, label: &str, call: &str) -> Vec<String> {
    let mut outputs = Vec::new();
    for (variant, code) in [
        ("unoptimized", rust::emit_unoptimized(graph).unwrap()),
        ("optimized", rust::emit(graph).unwrap()),
    ] {
        let directory = std::env::temp_dir().join(format!(
            "g0_ir_float64_{label}_{variant}_{}",
            std::process::id()
        ));
        fs::create_dir_all(&directory).unwrap();
        let source = directory.join("generated.rs");
        let binary = directory.join("generated");
        fs::write(
            &source,
            format!("{code}\nfn main() {{\n    println!(\"{{:?}}\", {call});\n}}\n"),
        )
        .unwrap();
        let compile = support::rustc()
            .args([
                source.as_os_str(),
                "--edition=2021".as_ref(),
                "-o".as_ref(),
                binary.as_os_str(),
            ])
            .output()
            .unwrap();
        assert!(
            compile.status.success(),
            "{label}/{variant}: generated Rust did not compile: {}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let output = Command::new(&binary).output().unwrap();
        assert!(
            output.status.success(),
            "{label}/{variant}: generated Rust failed"
        );
        let _ = fs::remove_dir_all(&directory);
        outputs.push(String::from_utf8(output.stdout).unwrap().trim().to_string());
    }
    outputs
}

// verifies: REQ-NUM-024
#[test]
fn erf_f64_matches_reference_values() {
    // Values from the closed forms / standard tables (Abramowitz-Stegun 7.1).
    for (x, expected) in [
        (0.0, 0.0),
        (1e-8, 1.128_379_167_095_512_6e-8),
        (0.1, 0.112_462_916_018_284_9),
        (0.5, 0.520_499_877_813_046_5),
        (1.0, 0.842_700_792_949_714_9),
        (1.5, 0.966_105_146_475_310_7),
        (2.0, 0.995_322_265_018_952_7),
        (3.0, 0.999_977_909_503_001_4),
        (4.0, 0.999_999_984_582_742_1),
        (5.9, 0.999_999_999_999_999_9),
    ] {
        for (input, output) in [(x, expected), (-x, -expected)] {
            let actual = kernels::erf_f64(input);
            assert!(
                (actual - output).abs() <= 2e-15,
                "erf({input}) = {actual:e}, expected {output:e}"
            );
        }
    }
    assert_eq!(kernels::erf_f64(6.0), 1.0);
    assert_eq!(kernels::erf_f64(-40.0), -1.0);
    assert!(kernels::erf_f64(f64::NAN).is_nan());
    // The generic entry point picks the per-type implementation.
    assert_eq!(kernels::erf(0.5f64), kernels::erf_f64(0.5));
    assert_eq!(kernels::erf(0.5f32), kernels::erf_f32(0.5));
}

// clarifies: REQ-NUM-005
#[test]
fn generic_kernels_keep_float32_results_and_run_in_float64() {
    let input = [0.25f32, -1.5, 3.0, 0.125, -0.75, 2.0];
    let shape = [2, 3];
    // f32 is the same function as before: compare with the closed form in f32.
    let softmax32 = kernels::softmax(&input, &shape, 1);
    let max = 3.0f32;
    let row: Vec<f32> = input[..3].iter().map(|v| (v - max).exp()).collect();
    let sum: f32 = row.iter().sum();
    assert_eq!(softmax32[2], row[2] / sum);

    let input64: Vec<f64> = input.iter().map(|v| f64::from(*v)).collect();
    let softmax64 = kernels::softmax(&input64, &shape, 1);
    let total: f64 = softmax64[..3].iter().sum();
    assert!((total - 1.0).abs() < 1e-15);
    assert_eq!(<f64 as Float>::from_usize(3), 3.0);
}

/// `1 + 1e-12` survives in float64 but not in float32.
// verifies: REQ-NUM-005
#[test]
fn reference_executor_runs_float64_arithmetic() {
    let mut graph = Graph::new("f64_arith");
    let x = graph.input("x", f64_tensor(&[2, 3])).unwrap();
    let w = graph
        .constant_f64(
            "w",
            f64_tensor(&[3, 2]),
            vec![1.0, 1e-12, 0.5, -0.25, 2.0, 1.0 / 3.0],
        )
        .unwrap();
    let b = graph
        .constant_f64("b", f64_tensor(&[2]), vec![1e-12, -1e-13])
        .unwrap();
    let product = graph.matmul("mm", x, w).unwrap();
    let biased = graph.add("bias", product, b).unwrap();
    let activated = graph
        .gelu_with_approximation("gelu", biased, "none")
        .unwrap();
    let normalized = graph
        .layer_norm("ln", activated, vec![2], 1e-12, None, None)
        .unwrap();
    let softmax = graph.softmax("sm", normalized).unwrap();
    let sum = graph.reduce_sum("sum", softmax, vec![1], true).unwrap();
    let out = graph.sub("out", sum, softmax).unwrap();
    graph.set_output(out).unwrap();

    let x_data = vec![1.0, 2.0, 3.0, -1.0, 0.5, 1e-9];
    let output = doubles(run(&graph, &[TensorValue::F64(x_data.clone())]));

    // Recompute directly in f64.
    let w_data = [1.0, 1e-12, 0.5, -0.25, 2.0, 1.0 / 3.0];
    let b_data = [1e-12, -1e-13];
    let mut expected = Vec::new();
    for row in 0..2 {
        let mut lane = [0.0f64; 2];
        for (column, slot) in lane.iter_mut().enumerate() {
            let mut acc = 0.0;
            for inner in 0..3 {
                acc += x_data[row * 3 + inner] * w_data[inner * 2 + column];
            }
            let value = acc + b_data[column];
            *slot = 0.5 * value * (1.0 + kernels::erf_f64(value / 2f64.sqrt()));
        }
        let mean = (lane[0] + lane[1]) / 2.0;
        let variance = ((lane[0] - mean).powi(2) + (lane[1] - mean).powi(2)) / 2.0;
        let normalized: Vec<f64> = lane
            .iter()
            .map(|v| (v - mean) / (variance + 1e-12).sqrt())
            .collect();
        let peak = normalized[0].max(normalized[1]);
        let exps: Vec<f64> = normalized.iter().map(|v| (v - peak).exp()).collect();
        let total: f64 = exps.iter().sum();
        let probabilities: Vec<f64> = exps.iter().map(|v| v / total).collect();
        let sum: f64 = probabilities.iter().sum();
        expected.extend(probabilities.iter().map(|p| sum - p));
    }
    assert_close(&output, &expected, 1e-13);

    // The f32 convenience API converts in and out.
    let executor = ReferenceExecutor::new(graph.clone()).unwrap();
    let narrowed = executor
        .execute_positional(&[&[1.0, 2.0, 3.0, -1.0, 0.5, 1e-9]])
        .unwrap();
    assert_eq!(narrowed.len(), 4);
}

// verifies: REQ-NUM-005
#[test]
fn float64_keeps_precision_float32_loses() {
    let mut graph = Graph::new("precision");
    let x = graph.input("x", f64_tensor(&[1])).unwrap();
    let tiny = graph
        .constant_f64("tiny", f64_tensor(&[1]), vec![1e-12])
        .unwrap();
    let sum = graph.add("sum", x, tiny).unwrap();
    let difference = graph.sub("difference", sum, x).unwrap();
    graph.set_output(difference).unwrap();
    let output = doubles(run(&graph, &[TensorValue::F64(vec![1.0])]));
    assert!((output[0] - 1e-12).abs() < 1e-24 + 1e-16 * 1e-12 + 2.3e-16);
    assert_ne!(output[0], 0.0);
}

// clarifies: REQ-OPS-044
#[test]
fn casts_convert_between_float32_float64_and_integers() {
    let mut graph = Graph::new("casts");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![4]))
        .unwrap();
    let wide = graph.cast("wide", x, DType::Float64).unwrap();
    let doubled = graph.add("doubled", wide, wide).unwrap();
    let ints = graph.cast("ints", doubled, DType::Int64).unwrap();
    let back = graph.cast("back", ints, DType::Float64).unwrap();
    let narrow = graph.cast("narrow", back, DType::Float32).unwrap();
    graph.set_output(narrow).unwrap();
    let output = run(&graph, &[TensorValue::F32(vec![1.25, -2.75, 1e6, 0.5])]);
    assert_eq!(output, TensorValue::F32(vec![2.0, -5.0, 2e6, 1.0]));
}

// clarifies: REQ-NUM-005
#[test]
fn data_movement_comparisons_and_range_work_on_float64() {
    let mut graph = Graph::new("movement");
    let x = graph.input("x", f64_tensor(&[2, 2])).unwrap();
    let t = graph.transpose("t", x, vec![1, 0]).unwrap();
    let c = graph.concat("c", vec![x, t], 0).unwrap();
    let r = graph.range("r", 0.0, 0.4, 0.1, DType::Float64).unwrap();
    let r = graph.reshape("rr", r, vec![1, 4]).unwrap();
    let r = graph.reshape("rr2", r, vec![2, 2]).unwrap();
    let rc = graph.concat("rc", vec![r, r], 0).unwrap();
    let m = graph.max("m", c, rc).unwrap();
    let clipped = graph.clip("clip", m, Some(0.15), Some(3.5)).unwrap();
    graph.set_output(clipped).unwrap();
    let output = doubles(run(&graph, &[TensorValue::F64(vec![1.0, 2.0, 3.0, 4.0])]));
    assert_eq!(output, vec![1.0, 2.0, 3.0, 3.5, 1.0, 3.0, 2.0, 3.5]);

    let range = kernels::range_float::<f64>(0.0, 0.1, 4);
    assert_eq!(range[3], 0.30000000000000004);
}

// clarifies: REQ-JSON-012
#[test]
fn float64_constants_round_trip_through_json_exactly() {
    let values = vec![
        0.1,
        1.0 + f64::EPSILON,
        -1e-300,
        1e300,
        123_456_789.123_456_79,
    ];
    let mut graph = Graph::new("json64");
    let x = graph.input("x", f64_tensor(&[5])).unwrap();
    let c = graph
        .constant_f64("c", f64_tensor(&[5]), values.clone())
        .unwrap();
    let y = graph.mul("y", x, c).unwrap();
    graph.set_output(y).unwrap();
    let text = json::to_json(&graph);
    assert!(text.contains("\"storage_dtype\":\"float64\""));
    let parsed = json::from_json(&text).unwrap();
    assert_eq!(parsed, graph);
    assert_eq!(parsed.values[c.0].data, Some(TensorData::Float64(values)));
}

// clarifies: REQ-VAL-004
#[test]
fn validation_keeps_float64_data_and_dtype_together() {
    let mut graph = Graph::new("mismatch");
    let c = graph
        .constant_f64("c", f64_tensor(&[2]), vec![1.0, 2.0])
        .unwrap();
    graph.set_output(c).unwrap();
    graph.values[c.0].tensor.dtype = DType::Float32;
    assert!(matches!(
        graph.validate(),
        Err(ValidationError::InvalidConstantDataType { .. })
    ));

    let mut graph = Graph::new("non_finite");
    let c = graph
        .constant_f64("c", f64_tensor(&[1]), vec![f64::INFINITY])
        .unwrap();
    graph.set_output(c).unwrap();
    assert!(matches!(
        graph.validate(),
        Err(ValidationError::NonFiniteConstantData { .. })
    ));

    // float64 storage needs a float64 tensor, and the other way round.
    let mut graph = Graph::new("storage");
    let c = graph
        .constant_external(
            "c",
            TensorType::new(DType::Float32, vec![2]),
            ExternalTensorData {
                package: "w.girw".into(),
                offset: 0,
                byte_length: 16,
                element_count: 2,
                storage_dtype: WeightStorageDType::Float64,
            },
        )
        .unwrap();
    graph.set_output(c).unwrap();
    assert!(matches!(
        graph.validate(),
        Err(ValidationError::InvalidExternalStorageDType { .. })
    ));
    assert_eq!(WeightStorageDType::Float64.bytes_for_elements(3), Some(24));
}

// clarifies: REQ-EXE-007
#[test]
fn float64_weights_load_from_a_package_in_the_executor_and_the_rust_backend() {
    let directory =
        std::env::temp_dir().join(format!("g0_ir_float64_package_{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let weights = [0.1f64, -0.2, 1.0 / 3.0, 1e-200];
    let mut builder = WeightPackageBuilder::new();
    builder
        .add(
            "w",
            WeightStorageDType::Float64,
            weights.len(),
            weights
                .iter()
                .flat_map(|v| v.to_le_bytes())
                .collect::<Vec<_>>(),
        )
        .unwrap();
    let references = builder.write_to(directory.join("w.girw")).unwrap();
    let mut reference = references[0].clone();
    reference.package = "w.girw".into();
    assert_eq!(reference.storage_dtype, WeightStorageDType::Float64);
    assert_eq!(reference.byte_length, 32);

    let mut graph = Graph::new("package64");
    let x = graph.input("x", f64_tensor(&[4])).unwrap();
    let w = graph
        .constant_external("w", f64_tensor(&[4]), reference)
        .unwrap();
    let y = graph.mul("y", x, w).unwrap();
    graph.set_output(y).unwrap();
    graph.validate().unwrap();

    let executor =
        ReferenceExecutor::new_with_resolver(graph.clone(), FileWeightResolver::new(&directory))
            .unwrap();
    let output = doubles(
        executor
            .execute_typed_positional(&[TensorValue::F64(vec![1.0, 2.0, 3.0, 4.0])])
            .unwrap(),
    );
    assert_eq!(output, vec![0.1, -0.4, 1.0, 4e-200]);

    // The Rust backend inlines float64 package weights.
    let code = rust::emit_with_resolver(&graph, &FileWeightResolver::new(&directory)).unwrap();
    assert!(code.contains("let w: &[f64] = &["), "{code}");
    let _ = fs::remove_dir_all(&directory);
}

// clarifies: REQ-OPT-006
#[test]
fn constant_folding_produces_float64_data() {
    let mut graph = Graph::new("fold64");
    let x = graph.input("x", f64_tensor(&[2])).unwrap();
    let a = graph
        .constant_f64("a", f64_tensor(&[2]), vec![0.1, 0.2])
        .unwrap();
    let b = graph
        .constant_f64("b", f64_tensor(&[2]), vec![0.2, 0.4])
        .unwrap();
    let folded = graph.add("folded", a, b).unwrap();
    let y = graph.mul("y", x, folded).unwrap();
    graph.set_output(y).unwrap();
    let optimized = optimize(&graph).unwrap();
    let constants = optimized
        .values
        .iter()
        .filter_map(|value| match &value.data {
            Some(TensorData::Float64(values)) => Some(values.clone()),
            _ => None,
        })
        .collect::<Vec<_>>();
    assert!(
        constants.contains(&vec![0.1 + 0.2, 0.2 + 0.4]),
        "{constants:?}"
    );
    assert_eq!(
        doubles(run(&optimized, &[TensorValue::F64(vec![1.0, 1.0])])),
        vec![0.1 + 0.2, 0.2 + 0.4]
    );
}

/// The generated Rust computes bit-identical float64 results to the
/// reference executor, including the paths that are f32-tuned for float32.
// verifies: REQ-RUST-007
#[test]
fn generated_rust_matches_the_executor_bit_for_bit() {
    let mut graph = Graph::new("emit64");
    let x = graph.input("x", f64_tensor(&[2, 3])).unwrap();
    let w = graph
        .constant_f64(
            "w",
            f64_tensor(&[3, 3]),
            (0..9).map(|i| (i as f64 - 4.0) / 7.0).collect::<Vec<_>>(),
        )
        .unwrap();
    let mm = graph.matmul("mm", x, w).unwrap();
    let added = graph.add("added", mm, x).unwrap();
    let sig = graph.sigmoid("sig", added).unwrap();
    let relu = graph.relu("relu", sig).unwrap();
    let tanh = graph.tanh("tanh", relu).unwrap();
    let erf = graph.erf("erf", tanh).unwrap();
    let ln = graph
        .layer_norm("ln", erf, vec![3], 1e-9, None, None)
        .unwrap();
    let sm = graph.softmax("sm", ln).unwrap();
    let t = graph.transpose("t", sm, vec![1, 0]).unwrap();
    let clipped = graph.clip("clip", t, Some(0.2), None).unwrap();
    let mean = graph.reduce_mean("mean", clipped, vec![0], false).unwrap();
    let wide = graph.range("r", 0.5, 1.5, 0.5, DType::Float64).unwrap();
    let out = graph.pow("out", mean, wide).unwrap();
    graph.set_output(out).unwrap();
    graph.validate_executable_f32().unwrap();

    let input = vec![0.5, -1.25, 2.0, 1e-3, 3.5, -0.75];
    let expected = doubles(run(&graph, &[TensorValue::F64(input.clone())]));
    let expected = expected.into_iter().map(f64::to_bits).collect::<Vec<_>>();
    let call = format!("run_emit64(&{input:?}).into_iter().map(f64::to_bits).collect::<Vec<_>>()");
    for printed in emitted_outputs(&graph, "emit", &call) {
        assert_eq!(printed, format!("{expected:?}"));
    }

    // A large float64 constant is embedded as bytes.
    let mut graph = Graph::new("big64");
    let x = graph.input("x", f64_tensor(&[4096])).unwrap();
    let c = graph
        .constant_f64(
            "c",
            f64_tensor(&[4096]),
            (0..4096).map(|i| i as f64 / 3.0).collect::<Vec<_>>(),
        )
        .unwrap();
    let y = graph.mul("y", x, c).unwrap();
    let s = graph.reduce_sum("s", y, vec![0], false).unwrap();
    graph.set_output(s).unwrap();
    let code = rust::emit_unoptimized(&graph).unwrap();
    assert!(code.contains("g0_ir_f64_from_bytes"));
    let ones = vec![1.0; 4096];
    let expected = doubles(run(&graph, &[TensorValue::F64(ones)]));
    for printed in emitted_outputs(&graph, "big", "run_big64(&vec![1.0f64; 4096])") {
        assert_eq!(printed, format!("{expected:?}"));
    }
}

/// Writes the canonical float64 spec fixture when `G0_IR_WRITE_SPEC_FIXTURE`
/// is set; otherwise checks it is up to date.
// clarifies: REQ-JSON-001
#[test]
fn float64_spec_fixture_is_canonical() {
    let mut graph = Graph::new("float64_constants");
    let x = graph.input("x", f64_tensor(&[2])).unwrap();
    let c = graph
        .constant_f64("scale", f64_tensor(&[2]), vec![0.1, 1.0 + f64::EPSILON])
        .unwrap();
    let y = graph.mul("y", x, c).unwrap();
    graph.set_output(y).unwrap();
    let root = if std::env::var_os("TEST_SRCDIR").is_some() {
        "crates/g0-ir"
    } else {
        env!("CARGO_MANIFEST_DIR")
    };
    let path =
        std::path::Path::new(root).join("tests/fixtures/spec/valid/float64_constants.g0-ir.json");
    let text = json::to_json(&graph);
    if std::env::var_os("G0_IR_WRITE_SPEC_FIXTURE").is_some() {
        fs::write(&path, format!("{text}\n")).unwrap();
    }
    let committed = fs::read_to_string(&path).unwrap();
    assert_eq!(committed.trim_end(), text);
}

fn check_oracle(graph: Graph, input: &[f64], expected: &[f64]) {
    let output = doubles(run(&graph, &[TensorValue::F64(input.to_vec())]));
    assert_close(&output, expected, 1e-14);
    let call = format!("run_{}(&{input:?})", graph.name);
    for text in emitted_outputs(&graph, &graph.name, &call) {
        let values = text[1..text.len() - 1]
            .split(", ")
            .map(|v| v.parse().unwrap())
            .collect::<Vec<_>>();
        assert_close(&values, expected, 1e-14);
    }
}

// verifies: REQ-NUM-021
#[test]
fn shifted_logits_preserve_odds_except_in_fully_masked_lanes() {
    let mut g = Graph::new("odds");
    let x = g.input("x", f64_tensor(&[2, 4])).unwrap();
    let plain = g.softmax_with_axis("plain", x, 0).unwrap();
    let masked = g.masked_softmax("masked", x, 0, -1000.).unwrap();
    let y = g.concat("both", [plain, masked], 0).unwrap();
    g.set_output(y).unwrap();
    // A unit gap gives odds of 1:e, including the partially masked column.
    let p = 1. / (1. + std::f64::consts::E);
    let q = 1. - p;
    check_oracle(
        g,
        &[1000., -1000., -1000., 7., 1001., -999., -1000., 7.],
        &[p, p, 0.5, 0.5, q, q, 0.5, 0.5, p, p, 0., 0.5, q, q, 0., 0.5],
    );
}

// verifies: REQ-NUM-022
#[test]
fn normalization_uses_channel_statistics_and_population_moments() {
    let mut g = Graph::new("moments");
    let x = g.input("x", f64_tensor(&[1, 2, 1, 2])).unwrap();
    let scale = g
        .constant_f64("scale", f64_tensor(&[2]), [2., -1.])
        .unwrap();
    let bias = g.constant_f64("bias", f64_tensor(&[2]), [1., 3.]).unwrap();
    let variance = g
        .constant_f64("variance", f64_tensor(&[2]), [1., 6.])
        .unwrap();
    let batch = g
        .batch_norm2d("batch", x, scale, bias, bias, variance, 3.)
        .unwrap();
    let layer = g
        .layer_norm("layer", x, [2], 3., Some(scale), Some(bias))
        .unwrap();
    let rms = g.rms_norm("rms", x, [2], 3., Some(scale)).unwrap();
    let y = g.concat("all", [batch, layer, rms], 0).unwrap();
    g.set_output(y).unwrap();
    // Batch divisors are 2 and 3. Both rows have mean 4, variances 1 and 0.
    let (a, b) = (20f64.sqrt(), 19f64.sqrt());
    check_oracle(
        g,
        &[3., 5., 4., 4.],
        &[
            [3., 5., 8. / 3., 8. / 3.],
            [0., 2.5, 1., 3.],
            [6. / a, -5. / a, 8. / b, -4. / b],
        ]
        .concat(),
    );
}

// verifies: REQ-NUM-023
#[test]
fn dilated_groups_and_padded_pooling_match_hand_computed_windows() {
    let mut g = Graph::new("windows");
    let x = g.input("x", f64_tensor(&[1, 2, 1, 4])).unwrap();
    let w = g
        .constant_f64("w", f64_tensor(&[2, 1, 1, 2]), [2., 3., -1., 2.])
        .unwrap();
    let b = g.constant_f64("b", f64_tensor(&[2]), [1., -1.]).unwrap();
    let pad = [0, 1, 0, 0];
    let c = g
        .conv2d("conv", x, w, Some(b), [1, 1], pad, [1, 2], 2)
        .unwrap();
    let max = g.max_pool2d("max", c, [1, 2], [1, 1], pad).unwrap();
    let avg = g.average_pool2d("avg", c, [1, 2], [1, 1], pad).unwrap();
    let padded = g.average_pool2d("padded", c, [1, 2], [1, 1], pad).unwrap();
    g.nodes.last_mut().unwrap().attributes.insert(
        "count_include_pad".into(),
        g0_ir::AttributeValue::Bool(true),
    );
    let y = g.concat("all", [c, max, avg, padded], 0).unwrap();
    g.set_output(y).unwrap();
    // Filter taps read (-1,1), (0,2), (1,3) with zero at -1.
    check_oracle(
        g,
        &[-1., -2., -3., -4., 1., 2., 3., 4.],
        &[
            [-5., -10., -15., 3., 4., 5.],
            [-5., -5., -10., 3., 4., 5.],
            [-5., -7.5, -12.5, 3., 3.5, 4.5],
            [-2.5, -7.5, -12.5, 1.5, 3.5, 4.5],
        ]
        .concat(),
    );
}
