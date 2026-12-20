mod support;

use std::fs;
use std::process::Command;

use g0_ir::backends::rust;
use g0_ir::serialization::json;
use g0_ir::{
    optimize, DType, Graph, Operation, ReferenceExecutor, TensorType, TensorValue, ValidationError,
};

fn tensor(dtype: DType, shape: &[usize]) -> TensorType {
    TensorType::new(dtype, shape.to_vec())
}

fn run(graph: &Graph, inputs: &[TensorValue]) -> TensorValue {
    ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(inputs)
        .unwrap()
}

/// Compiles the emitted Rust and returns the printed result of `call`.
fn emitted_output(graph: &Graph, label: &str, call: &str) -> String {
    let optimized = rust::emit(graph).unwrap();
    let code = rust::emit_unoptimized(graph).unwrap();
    let directory =
        std::env::temp_dir().join(format!("g0_ir_opset3_{label}_{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("generated.rs");
    let binary = directory.join("generated");
    fs::write(
        &source,
        format!("{code}\nmod optimized {{ {optimized} }}\nfn main() {{\n    let output = {call};\n    assert_eq!(output, optimized::{call});\n    println!(\"{{:?}}\", output);\n}}\n"),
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
        "{label}: generated Rust did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let output = Command::new(&binary).output().unwrap();
    assert!(output.status.success(), "{label}: generated Rust failed");
    let _ = fs::remove_dir_all(&directory);
    String::from_utf8(output.stdout).unwrap().trim().to_string()
}

// verifies: REQ-NUM-007
// verifies: REQ-RUST-006
#[test]
fn comparisons_and_logical_operations_produce_bool() {
    let mut graph = Graph::new("compare");
    let left = graph
        .input("left", tensor(DType::Float32, &[2, 3]))
        .unwrap();
    let right = graph.input("right", tensor(DType::Float32, &[3])).unwrap();
    let less = graph.compare("less", Operation::Less, left, right).unwrap();
    let equal = graph
        .compare("equal", Operation::Equal, left, right)
        .unwrap();
    let greater_or_equal = graph
        .compare("ge", Operation::GreaterOrEqual, left, right)
        .unwrap();
    let either = graph.logical_or("either", less, equal).unwrap();
    let both = graph.logical_and("both", either, greater_or_equal).unwrap();
    let output = graph.logical_not("output", both).unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(graph.opset_version, 3);
    assert_eq!(graph.tensor(output).unwrap().dtype, DType::Bool);

    let left_data = vec![1.0, 2.0, 3.0, 4.0, 0.0, 6.0];
    let right_data = vec![2.0, 2.0, 2.0];
    // less|equal = x <= 2; both = x == 2; output = x != 2.
    let expected = vec![true, false, true, true, true, true];
    assert_eq!(
        run(
            &graph,
            &[
                TensorValue::F32(left_data.clone()),
                TensorValue::F32(right_data.clone())
            ]
        ),
        TensorValue::Bool(expected.clone())
    );
    let stdout = emitted_output(
        &graph,
        "compare",
        &format!("run_compare(&{left_data:?}, &{right_data:?})"),
    );
    assert_eq!(stdout, format!("{expected:?}"));
}

// clarifies: REQ-OPS-045
#[test]
fn integer_comparisons_build_a_causal_mask() {
    let mut graph = Graph::new("causal");
    let rows = graph.range("rows", 0.0, 3.0, 1.0, DType::Int64).unwrap();
    let rows = graph.unsqueeze("rows_column", rows, vec![1]).unwrap();
    let columns = graph.range("columns", 0.0, 3.0, 1.0, DType::Int64).unwrap();
    let visible = graph
        .compare("visible", Operation::LessOrEqual, columns, rows)
        .unwrap();
    let scores = graph
        .input("scores", tensor(DType::Float32, &[3, 3]))
        .unwrap();
    let floor = graph
        .constant_f32("floor", tensor(DType::Float32, &[1]), vec![-1e9])
        .unwrap();
    let output = graph
        .where_select("output", visible, scores, floor)
        .unwrap();
    graph.set_output(output).unwrap();

    let scores_data = (1..=9).map(|value| value as f32).collect::<Vec<_>>();
    let expected = vec![1.0, -1e9, -1e9, 4.0, 5.0, -1e9, 7.0, 8.0, 9.0];
    assert_eq!(
        run(&graph, &[TensorValue::F32(scores_data.clone())]),
        TensorValue::F32(expected.clone())
    );
    let stdout = emitted_output(&graph, "causal", &format!("run_causal(&{scores_data:?})"));
    assert_eq!(stdout, format!("{expected:?}"));

    // Range has no inputs, so the optimizer folds the whole mask.
    let optimized = optimize(&graph).unwrap();
    assert!(!optimized
        .nodes
        .iter()
        .any(|node| matches!(node.operation, Operation::Range | Operation::LessOrEqual)));
}

// verifies: REQ-NUM-008
// verifies: REQ-RUST-006
#[test]
fn cast_converts_between_float_integer_and_bool() {
    let mut graph = Graph::new("casts");
    let input = graph.input("input", tensor(DType::Float32, &[5])).unwrap();
    let integers = graph.cast("integers", input, DType::Int64).unwrap();
    let flags = graph.cast("flags", integers, DType::Bool).unwrap();
    let back = graph.cast("back", flags, DType::Float32).unwrap();
    let scaled = graph.cast("scaled", integers, DType::Float32).unwrap();
    let output = graph.add("output", back, scaled).unwrap();
    graph.set_output(output).unwrap();

    let input_data = vec![-1.7, -0.4, 0.0, 0.9, 2.5];
    // Truncation toward zero: [-1, 0, 0, 0, 2]; flags: [1, 0, 0, 0, 1].
    let expected = vec![0.0, 0.0, 0.0, 0.0, 3.0];
    assert_eq!(
        run(&graph, &[TensorValue::F32(input_data.clone())]),
        TensorValue::F32(expected.clone())
    );
    let stdout = emitted_output(&graph, "casts", &format!("run_casts(&{input_data:?})"));
    assert_eq!(stdout, format!("{expected:?}"));

    let mut wrapping = Graph::new("wrap");
    let input = wrapping.input("input", tensor(DType::Int64, &[1])).unwrap();
    let output = wrapping.cast("output", input, DType::Int32).unwrap();
    wrapping.set_output(output).unwrap();
    assert_eq!(
        run(
            &wrapping,
            &[TensorValue::I64(vec![i64::from(i32::MAX) + 1])]
        ),
        TensorValue::I64(vec![i64::from(i32::MIN)])
    );
}

// clarifies: REQ-NUM-024
#[test]
fn erf_log_and_exact_gelu_match_reference_values() {
    let mut graph = Graph::new("special");
    let input = graph.input("input", tensor(DType::Float32, &[4])).unwrap();
    let erf = graph.erf("erf", input).unwrap();
    let exact = graph
        .gelu_with_approximation("exact", input, "none")
        .unwrap();
    let positive = graph.exp("positive", input).unwrap();
    let log = graph.log("log", positive).unwrap();
    let joined = graph.concat("joined", vec![erf, exact], 0).unwrap();
    let output = graph.concat("output", vec![joined, log], 0).unwrap();
    graph.set_output(output).unwrap();

    let input_data = vec![0.5, 1.0, -2.0, 0.0];
    let TensorValue::F32(values) = run(&graph, &[TensorValue::F32(input_data.clone())]) else {
        panic!("expected float output");
    };
    let erf_reference = [0.520_499_9, 0.842_700_8, -0.995_322_3, 0.0];
    let gelu_reference = input_data
        .iter()
        .zip(&erf_reference)
        .map(|(x, _)| {
            let phi = 0.5 * (1.0 + libm_erf(*x as f64 / std::f64::consts::SQRT_2));
            (*x as f64 * phi) as f32
        })
        .collect::<Vec<_>>();
    for (index, expected) in erf_reference
        .iter()
        .chain(&gelu_reference)
        .chain(&input_data)
        .enumerate()
    {
        assert!(
            (values[index] - expected).abs() < 2e-6,
            "index {index}: {} vs {expected}",
            values[index]
        );
    }
    let stdout = emitted_output(&graph, "special", &format!("run_special(&{input_data:?})"));
    assert_eq!(stdout, format!("{values:?}"));
}

// verifies: REQ-NUM-024
#[test]
fn erf_stays_within_its_error_bound_over_the_whole_range() {
    for step in -3000..=3000 {
        let x = step as f32 * 0.002;
        let expected = if x.abs() <= 3.0 {
            libm_erf(f64::from(x))
        } else {
            f64::from(x.signum()) * (1.0 - erfc_tail(f64::from(x.abs())))
        };
        let error = (f64::from(g0_ir::kernels::erf(x)) - expected).abs();
        assert!(error < 3e-7, "erf({x}) error {error:e}");
    }
    assert!(g0_ir::kernels::erf(0.0f32).abs() < 3e-7);
    assert_eq!(g0_ir::kernels::erf(10.0f32), 1.0);
    assert_eq!(g0_ir::kernels::erf(-10.0f32), -1.0);
}

/// `erfc(x)` for `x >= 3` from its continued fraction.
fn erfc_tail(x: f64) -> f64 {
    let mut fraction = 0.0;
    for k in (1..80).rev() {
        fraction = (k as f64 / 2.0) / (x + fraction);
    }
    (-x * x).exp() / (std::f64::consts::PI.sqrt() * (x + fraction))
}

/// Taylor series for the central interval.
fn libm_erf(x: f64) -> f64 {
    let mut term = x;
    let mut sum = x;
    for n in 1..60 {
        term *= -x * x / n as f64;
        sum += term / (2 * n + 1) as f64;
    }
    sum * 2.0 / std::f64::consts::PI.sqrt()
}

// clarifies: REQ-JSON-010
#[test]
fn opset3_operations_require_opset3_and_round_trip_through_json() {
    let mut graph = Graph::new("json_opset3");
    let input = graph.input("input", tensor(DType::Float32, &[2])).unwrap();
    let positions = graph
        .range("positions", 0.0, 2.0, 1.0, DType::Int64)
        .unwrap();
    let as_float = graph.cast("as_float", positions, DType::Float32).unwrap();
    let mask = graph
        .compare("mask", Operation::Greater, input, as_float)
        .unwrap();
    let output = graph.cast("output", mask, DType::Float32).unwrap();
    graph.set_output(output).unwrap();
    graph.validate().unwrap();

    let serialized = json::to_json(&graph);
    assert!(serialized.contains("\"opset_version\":3"));
    let restored = json::from_json(&serialized).unwrap();
    assert_eq!(json::to_json(&restored), serialized);

    let downgraded = serialized.replacen("\"opset_version\":3", "\"opset_version\":2", 1);
    assert!(json::from_json(&downgraded).is_err());

    let mut invalid = graph.clone();
    invalid.opset_version = 2;
    assert!(invalid.validate().is_err());

    let mut bad_cast = graph.clone();
    let cast = bad_cast
        .nodes
        .iter_mut()
        .find(|node| node.operation == Operation::Cast)
        .unwrap();
    cast.attributes.insert(
        "to".to_string(),
        g0_ir::AttributeValue::String("int64".to_string()),
    );
    assert!(matches!(
        bad_cast.validate(),
        Err(ValidationError::InvalidAttribute { .. })
    ));
}

/// Products round to FP32 before the FP64 sum, starting with the bias.
// verifies: REQ-NUM-017
#[test]
fn conv2d_fast_path_rounds_like_the_plain_loop() {
    let (batch, cin, h, w, cout, k) = (2usize, 3usize, 7usize, 6usize, 4usize, 3usize);
    let (strides, pads) = ([2usize, 1usize], [1usize, 0usize, 1usize, 2usize]);
    let input: Vec<f32> = (0..batch * cin * h * w)
        .map(|i| ((i * 37 + 11) % 101) as f32 / 7.3 - 6.1)
        .collect();
    let weights: Vec<f32> = (0..cout * cin * k * k)
        .map(|i| ((i * 13 + 5) % 47) as f32 / 9.7 - 2.3)
        .collect();
    let bias: Vec<f32> = (0..cout).map(|i| i as f32 * 0.37 - 0.5).collect();
    let oh = (h + pads[0] + pads[2] - k) / strides[0] + 1;
    let ow = (w + pads[1] + pads[3] - k) / strides[1] + 1;
    let output_shape = [batch, cout, oh, ow];
    for bias in [Some(&bias[..]), None] {
        let fast = g0_ir::kernels::conv2d(
            &input,
            &[batch, cin, h, w],
            &weights,
            &[cout, cin, k, k],
            bias,
            strides,
            pads,
            [1, 1],
            1,
            &output_shape,
        );
        let mut expected = Vec::new();
        for n in 0..batch {
            for oc in 0..cout {
                for oy in 0..oh {
                    for ox in 0..ow {
                        let mut sum = f64::from(bias.map_or(0.0, |bias| bias[oc]));
                        for c in 0..cin {
                            for ky in 0..k {
                                for kx in 0..k {
                                    let y = (oy * strides[0] + ky) as isize - pads[0] as isize;
                                    let x = (ox * strides[1] + kx) as isize - pads[1] as isize;
                                    if y < 0 || y >= h as isize || x < 0 || x >= w as isize {
                                        continue;
                                    }
                                    let product = input
                                        [((n * cin + c) * h + y as usize) * w + x as usize]
                                        * weights[((oc * cin + c) * k + ky) * k + kx];
                                    sum += f64::from(product);
                                }
                            }
                        }
                        expected.push(sum as f32);
                    }
                }
            }
        }
        let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
        assert_eq!(bits(&fast), bits(&expected));
    }
}

// verifies: REQ-NUM-017
// verifies: REQ-NUM-018
#[test]
fn convolution_starts_with_bias_before_adding_rounded_products() {
    // At 2^54 the initial 1 disappears even in f64. Adding bias last gives 1.
    // At 2^24 both units survive. The rounded 4097² cancels in both positions.
    let large = (1u64 << 54) as f32;
    let x = [
        large,
        16_777_216.,
        -large,
        1.,
        0.,
        -16_777_216.,
        4097.,
        4097.,
        -16_785_408.,
        -16_785_408.,
    ];
    for dilation in [1, 2] {
        let mut graph = Graph::new("bias_first");
        let f32_ty = |shape: &[usize]| tensor(DType::Float32, shape);
        let input = graph.input("x", f32_ty(&[1, 5, 1, 2])).unwrap();
        let weights = graph
            .constant_f32("w", f32_ty(&[1, 5, 1, 1]), vec![1., 1., 1., 4097., 1.])
            .unwrap();
        let bias = graph.constant_f32("b", f32_ty(&[1]), vec![1.]).unwrap();
        let y = graph
            .conv2d(
                "y",
                input,
                weights,
                Some(bias),
                [1; 2],
                [0; 4],
                [dilation; 2],
                1,
            )
            .unwrap();
        graph.set_output(y).unwrap();
        let executor = ReferenceExecutor::new(graph.clone()).unwrap();
        assert_eq!(executor.execute_positional(&[&x]).unwrap(), [0., 2.]);
        assert_eq!(
            emitted_output(&graph, "bias_first", &format!("run_bias_first(&{x:?})")),
            "[0.0, 2.0]"
        );
    }
}

// verifies: REQ-NUM-020
#[test]
fn double_products_retain_the_low_bit() {
    // 4097² is exactly 16_785_409 in f64 and rounds down by one in f32.
    let x = [4097.0f64, -16_785_408.];
    let w = [4097., 1.];
    assert_eq!(
        g0_ir::kernels::matmul(&x, &[1, 2], &w, &[2, 1], &[1, 1]),
        [1.]
    );
    for dilation in [1, 2] {
        assert_eq!(
            g0_ir::kernels::conv2d(
                &x,
                &[1, 2, 1, 1],
                &w,
                &[1, 2, 1, 1],
                None,
                [1; 2],
                [0; 4],
                [dilation; 2],
                1,
                &[1; 4]
            ),
            [1.]
        );
    }
}

// verifies: REQ-NUM-017
// verifies: REQ-NUM-019
#[test]
fn convolution_preserves_small_terms_across_tiles_and_channel_chunks() {
    // The large case crosses the parallel threshold with a partial last chunk.
    for (groups, dilation, channels, outputs, width) in
        [(1, 1, 257, 19, 900), (2, 1, 3, 6, 9), (1, 2, 3, 5, 7)]
    {
        let mut input = vec![0.0f32; groups * channels * width];
        for group in input.chunks_mut(channels * width) {
            group[..width].fill(16_777_216.0);
            group[width..2 * width].fill(1.0);
            group[2 * width..3 * width].fill(-16_777_216.0);
            if channels > 3 {
                // Only the first column loses the small term in forward order.
                group[3 * width] = (1u64 << 60) as f32;
                group[4 * width] = -group[3 * width];
            }
        }
        let mut weights = vec![0.0; outputs * channels];
        for (i, row) in weights.chunks_mut(channels).enumerate() {
            row[..3].copy_from_slice(&[1.0, (i + 1) as f32, 1.0]);
            if channels > 3 {
                row[3..5].fill(1.);
            }
        }
        let y = g0_ir::kernels::conv2d(
            &input,
            &[1, groups * channels, 1, width],
            &weights,
            &[outputs, channels, 1, 1],
            None,
            [1; 2],
            [0; 4],
            [dilation; 2],
            groups,
            &[1, outputs, 1, width],
        );
        assert_eq!(y.len(), outputs * width);
        for (i, plane) in y.chunks_exact(width).enumerate() {
            let first = if channels > 3 { 0. } else { (i + 1) as f32 };
            assert_eq!(plane[0], first);
            assert!(plane[1..].iter().all(|&v| v == (i + 1) as f32));
        }
    }
}

// verifies: REQ-NUM-006
// verifies: REQ-RUST-006
#[test]
fn integer_arithmetic_wraps_at_the_logical_width() {
    for (dtype, lo, hi) in [
        (DType::Int32, i32::MIN as i64, i32::MAX as i64),
        (DType::Int64, i64::MIN, i64::MAX),
    ] {
        let mut g = Graph::new("limits");
        let x = g.input("x", tensor(dtype.clone(), &[3])).unwrap();
        let y = g.input("y", tensor(dtype.clone(), &[3])).unwrap();
        let sum = g.add("sum", x, y).unwrap();
        let diff = g.sub("diff", x, y).unwrap();
        let product = g.mul("product", x, y).unwrap();
        let joined = g.concat("all", [sum, diff, product], 0).unwrap();
        g.set_output(joined).unwrap();
        let expected = vec![lo, lo + 1, -2, hi - 1, hi, 0, hi, lo, 1];
        let left = vec![hi, lo, hi];
        let right = vec![1, 1, hi];
        let call = format!("run_limits(&{left:?}, &{right:?})");
        assert_eq!(
            run(&g, &[TensorValue::I64(left), TensorValue::I64(right)]),
            TensorValue::I64(expected.clone())
        );
        assert_eq!(
            emitted_output(&g, dtype.as_str(), &call),
            format!("{expected:?}")
        );
    }
}

// verifies: REQ-OPS-045
#[test]
fn integer_range_preserves_exact_attributes_and_lengths() {
    let edge = (1i64 << 53) + 1;
    for (start, limit, delta, expected) in [
        (edge, edge + 4, 1, vec![edge, edge + 1, edge + 2, edge + 3]),
        (edge, edge + 1, 1, vec![edge]),
        (
            i64::MAX,
            i64::MAX - 3,
            -1,
            vec![i64::MAX, i64::MAX - 1, i64::MAX - 2],
        ),
        (
            i64::MIN,
            i64::MIN + 3,
            1,
            vec![i64::MIN, i64::MIN + 1, i64::MIN + 2],
        ),
        (0, 3, -1, vec![]),
    ] {
        let mut graph = Graph::new("exact_range");
        let value = graph
            .range_i64("r", start, limit, delta, DType::Int64)
            .unwrap();
        graph.set_output(value).unwrap();
        graph = g0_ir::serialization::json::from_json(&g0_ir::serialization::json::to_json(&graph))
            .unwrap();
        graph.validate().unwrap();
        assert_eq!(graph.values[value.0].tensor.shape, vec![expected.len()]);
        assert_eq!(run(&graph, &[]), TensorValue::I64(expected.clone()));
        assert_eq!(
            emitted_output(&graph, "exact_range", "run_exact_range()"),
            format!("{expected:?}")
        );
    }
    let mut invalid = Graph::new("invalid");
    assert!(invalid
        .range_i64("r", i64::MIN, i64::MAX, 1, DType::Int64)
        .is_err());
    assert!(invalid.range("r", 0.5, 2., 1., DType::Int64).is_err());
    assert!(invalid.nodes.is_empty());
}
