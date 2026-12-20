mod support;

use std::fs;
use std::process::Command;

use g0_ir::backends::rust;
use g0_ir::{DType, Graph, ReferenceExecutor, TensorType, TensorValue, ValueId};

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn constant(graph: &mut Graph, name: &str, shape: &[usize], scale: f32) -> ValueId {
    let count = shape.iter().product::<usize>();
    let data: Vec<f32> = (0..count)
        .map(|index| ((index * 7 + 3) % 11) as f32 * 0.25 * scale - 0.5)
        .collect();
    graph.constant_f32(name, f32_tensor(shape), data).unwrap()
}

/// Compiles the emitted Rust for `graph`, runs it on deterministic inputs,
/// and compares the printed result with the reference executor.
fn assert_emitted_matches_executor(graph: Graph) {
    let inputs = graph
        .inputs
        .iter()
        .map(|id| {
            let count = graph.values[id.0].tensor.shape.iter().product::<usize>();
            (0..count)
                .map(|index| ((index * 5 + 1) % 9) as f32 * 0.3 - 1.0)
                .collect::<Vec<f32>>()
        })
        .collect::<Vec<_>>();
    let slices = inputs.iter().map(Vec::as_slice).collect::<Vec<_>>();
    let expected = ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_positional(&slices)
        .unwrap();

    for (label, code) in [
        ("unoptimized", rust::emit_unoptimized(&graph).unwrap()),
        ("optimized", rust::emit(&graph).unwrap()),
    ] {
        assert!(code.contains(&format!("pub fn run_{}(", graph.name)));
        let arguments = inputs
            .iter()
            .map(|values| format!("&{values:?}"))
            .collect::<Vec<_>>()
            .join(", ");
        let directory = std::env::temp_dir().join(format!(
            "g0_ir_rust_emitter_opset2_{}_{}_{label}",
            graph.name,
            std::process::id()
        ));
        fs::create_dir_all(&directory).unwrap();
        let source = directory.join("generated.rs");
        let binary = directory.join("generated");
        fs::write(
            &source,
            format!(
                "{code}\nfn main() {{\n    println!(\"{{:?}}\", run_{}({arguments}));\n}}\n",
                graph.name
            ),
        )
        .unwrap();

        let compile = support::rustc()
            .args([
                source.as_os_str(),
                "-O".as_ref(),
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
        let run = Command::new(&binary).output().unwrap();
        assert!(run.status.success(), "{label}: generated Rust failed");
        let stdout = String::from_utf8(run.stdout).unwrap();
        let actual = stdout
            .trim()
            .trim_start_matches('[')
            .trim_end_matches(']')
            .split(',')
            .filter(|part| !part.trim().is_empty())
            .map(|part| part.trim().parse::<f32>().unwrap())
            .collect::<Vec<_>>();
        assert_eq!(actual.len(), expected.len(), "{label}: {stdout}");
        for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
            assert!(
                (actual - expected).abs() < 1e-5,
                "{label}: index {index}: {actual} vs {expected}"
            );
        }
        let _ = fs::remove_dir_all(&directory);
    }
}

// verifies: REQ-RUST-004
#[test]
fn emits_elementwise_and_reduction_operations() {
    let mut graph = Graph::new("elementwise_reduction");
    let input = graph.input("input", f32_tensor(&[2, 3])).unwrap();
    let offset = constant(&mut graph, "offset", &[3], 1.0);
    let shifted = graph.sub("shifted", input, offset).unwrap();
    let scale = constant(&mut graph, "scale", &[2, 1], 1.0);
    let scaled = graph.mul("scaled", shifted, scale).unwrap();
    let divisor = graph
        .constant_f32("divisor", f32_tensor(&[1]), vec![2.0])
        .unwrap();
    let divided = graph.div("divided", scaled, divisor).unwrap();
    let negated = graph.neg("negated", divided).unwrap();
    let activated = graph.gelu("activated", negated).unwrap();
    let swish = graph.silu("swish", activated).unwrap();
    let exponent = graph.exp("exponent", swish).unwrap();
    let positive = graph.add("positive", exponent, exponent).unwrap();
    let root = graph.sqrt("root", positive).unwrap();
    let mean = graph.reduce_mean("mean", root, vec![-1], false).unwrap();
    let total = graph.reduce_sum("total", root, vec![0, 1], true).unwrap();
    let maximum = graph.reduce_max("maximum", root, vec![0], true).unwrap();
    let flat_max = graph.reshape("flat_max", maximum, vec![3]).unwrap();
    let joined = graph.add("joined", flat_max, total).unwrap();
    let joined = graph.reshape("joined_flat", joined, vec![3]).unwrap();
    let output = graph.concat("output", vec![mean, joined], 0).unwrap();
    graph.set_output(output).unwrap();
    assert_emitted_matches_executor(graph);
}

// verifies: REQ-RUST-004
#[test]
fn emits_batched_matmul_and_softmax_on_any_axis() {
    let mut graph = Graph::new("matmul_softmax");
    let left = graph.input("left", f32_tensor(&[2, 2, 3])).unwrap();
    let right = constant(&mut graph, "right", &[3, 2], 1.0);
    let product = graph.matmul("product", left, right).unwrap();
    let softmaxed = graph.softmax_with_axis("softmaxed", product, 0).unwrap();
    let output = graph.softmax_with_axis("output", softmaxed, 1).unwrap();
    graph.set_output(output).unwrap();
    assert_emitted_matches_executor(graph);
}

// verifies: REQ-RUST-004
#[test]
fn emits_shape_operations() {
    let mut graph = Graph::new("shape_operations");
    let input = graph.input("input", f32_tensor(&[1, 4, 2])).unwrap();
    let sliced = graph
        .slice(
            "sliced",
            input,
            vec![-1, 0],
            vec![0, 2],
            Some(vec![1, 2]),
            Some(vec![-2, 1]),
        )
        .unwrap();
    let squeezed = graph.squeeze("squeezed", sliced, vec![0]).unwrap();
    let unsqueezed = graph.unsqueeze("unsqueezed", squeezed, vec![0, 3]).unwrap();
    let expanded = graph
        .expand("expanded", unsqueezed, vec![2, 2, 2, 1])
        .unwrap();
    let padded = graph
        .pad("padded", expanded, vec![0, 1, 0, 0, 0, 0, 1, 2], 0.5)
        .unwrap();
    let transposed = graph
        .transpose("transposed", padded, vec![3, 0, 2, 1])
        .unwrap();
    let output = graph.reshape("output", transposed, vec![54]).unwrap();
    graph.set_output(output).unwrap();
    assert_emitted_matches_executor(graph);
}

// verifies: REQ-RUST-004
#[test]
fn emits_cnn_operations() {
    let mut graph = Graph::new("cnn");
    let input = graph.input("input", f32_tensor(&[1, 2, 5, 5])).unwrap();
    let weights = constant(&mut graph, "weights", &[4, 1, 3, 3], 0.5);
    let bias = constant(&mut graph, "bias", &[4], 1.0);
    let convolved = graph
        .conv2d(
            "convolved",
            input,
            weights,
            Some(bias),
            [1, 1],
            [1, 1, 1, 1],
            [1, 1],
            2,
        )
        .unwrap();
    let scale = constant(&mut graph, "scale", &[4], 1.0);
    let shift = constant(&mut graph, "shift", &[4], 0.5);
    let mean = constant(&mut graph, "mean", &[4], 0.25);
    let variance = graph
        .constant_f32("variance", f32_tensor(&[4]), vec![1.0, 2.0, 0.5, 3.0])
        .unwrap();
    let normalized = graph
        .batch_norm2d("normalized", convolved, scale, shift, mean, variance, 1e-5)
        .unwrap();
    let relu = graph.relu("relu", normalized).unwrap();
    let pooled = graph
        .max_pool2d("pooled", relu, [2, 2], [2, 2], [0, 0, 0, 0])
        .unwrap();
    let averaged = graph
        .average_pool2d("averaged", pooled, [2, 2], [1, 1], [1, 1, 0, 0])
        .unwrap();
    let output = graph.reshape("output", averaged, vec![4 * 2 * 2]).unwrap();
    graph.set_output(output).unwrap();
    assert_emitted_matches_executor(graph);
}

// verifies: REQ-RUST-004
#[test]
fn emits_normalization_operations() {
    let mut graph = Graph::new("normalizations");
    let input = graph.input("input", f32_tensor(&[2, 3, 4])).unwrap();
    let scale = constant(&mut graph, "scale", &[4], 1.0);
    let bias = constant(&mut graph, "bias", &[4], 0.5);
    let layered = graph
        .layer_norm("layered", input, vec![4], 1e-5, Some(scale), Some(bias))
        .unwrap();
    let rms_scale = constant(&mut graph, "rms_scale", &[3, 4], 0.75);
    let output = graph
        .rms_norm("output", layered, vec![3, 4], 1e-5, Some(rms_scale))
        .unwrap();
    graph.set_output(output).unwrap();
    assert_emitted_matches_executor(graph);
}

// verifies: REQ-RUST-004
#[test]
fn opset1_graphs_do_not_embed_the_kernels() {
    let mut graph = Graph::new("plain");
    let input = graph.input("input", f32_tensor(&[1, 2])).unwrap();
    let output = graph.relu("output", input).unwrap();
    graph.set_output(output).unwrap();
    assert!(!rust::emit_unoptimized(&graph)
        .unwrap()
        .contains("g0_ir_kernels"));
}

/// Compiles `code` with a `main` that prints `call`'s result and returns
/// stdout.
fn compile_and_run(label: &str, code: &str, call: &str) -> String {
    let directory = std::env::temp_dir().join(format!(
        "g0_ir_rust_emitter_typed_{label}_{}",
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
        "{label}: generated Rust did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&binary).output().unwrap();
    assert!(run.status.success(), "{label}: generated Rust failed");
    let _ = fs::remove_dir_all(&directory);
    String::from_utf8(run.stdout).unwrap().trim().to_string()
}

// clarifies: REQ-RUST-006
#[test]
fn emits_gather_with_integer_indices() {
    let mut graph = Graph::new("embedding");
    let ids = graph
        .input("ids", TensorType::new(DType::Int64, vec![2, 2]))
        .unwrap();
    let table = constant(&mut graph, "table", &[5, 3], 1.0);
    let embedded = graph.gather("embedded", table, ids, 0).unwrap();
    let picks = graph
        .constant_i64("picks", TensorType::new(DType::Int64, vec![2]), vec![2, -3])
        .unwrap();
    let columns = graph.gather("output", embedded, picks, -1).unwrap();
    graph.set_output(columns).unwrap();

    let ids_data = vec![4i64, 0, -1, 2];
    let expected = ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(&[TensorValue::I64(ids_data.clone())])
        .unwrap();
    let code = rust::emit(&graph).unwrap();
    assert!(code.contains("ids: &[i64]"));
    let stdout = compile_and_run("gather", &code, &format!("run_embedding(&{ids_data:?})"));
    assert_eq!(stdout, format!("{:?}", expected.as_f32().unwrap()));
}

// clarifies: REQ-RUST-006
#[test]
fn emits_where_and_typed_movement() {
    let mut graph = Graph::new("masked");
    let mask = graph
        .input("mask", TensorType::new(DType::Bool, vec![2, 1]))
        .unwrap();
    let padded = graph.pad("padded", mask, vec![0, 0, 0, 1], 1.0).unwrap();
    let transposed = graph.transpose("transposed", padded, vec![1, 0]).unwrap();
    let scores = graph.input("scores", f32_tensor(&[2, 2])).unwrap();
    let floor = graph
        .constant_f32("floor", f32_tensor(&[1]), vec![-1e9])
        .unwrap();
    let output = graph
        .where_select("output", transposed, scores, floor)
        .unwrap();
    graph.set_output(output).unwrap();

    let expected = ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(&[
            TensorValue::Bool(vec![false, true]),
            TensorValue::F32(vec![1.0, 2.0, 3.0, 4.0]),
        ])
        .unwrap();
    let code = rust::emit(&graph).unwrap();
    assert!(code.contains("mask: &[bool]"));
    let stdout = compile_and_run(
        "where",
        &code,
        "run_masked(&[false, true], &[1.0, 2.0, 3.0, 4.0])",
    );
    assert_eq!(stdout, format!("{:?}", expected.as_f32().unwrap()));
}

// clarifies: REQ-RUST-006
#[test]
fn emits_integer_arithmetic_and_integer_outputs() {
    let mut graph = Graph::new("positions");
    let ids = graph
        .input("ids", TensorType::new(DType::Int64, vec![2, 3]))
        .unwrap();
    let offset = graph
        .constant_i64(
            "offset",
            TensorType::new(DType::Int64, vec![3]),
            vec![1, 2, 3],
        )
        .unwrap();
    let shifted = graph.add("shifted", ids, offset).unwrap();
    let scaled = graph.mul("scaled", shifted, shifted).unwrap();
    let output = graph.sub("output", scaled, ids).unwrap();
    graph.set_output(output).unwrap();

    let expected = ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(&[TensorValue::I64(vec![0, 1, 2, 3, 4, 5])])
        .unwrap();
    let code = rust::emit(&graph).unwrap();
    assert!(code.contains("-> Vec<i64>"));
    let stdout = compile_and_run("integers", &code, "run_positions(&[0, 1, 2, 3, 4, 5])");
    assert_eq!(stdout, format!("{:?}", expected.as_i64().unwrap()));
}

// verifies: REQ-RUST-010
#[test]
fn rust_profile_rejects_float_arithmetic_on_integers() {
    let mut graph = Graph::new("integer_exp");
    let input = graph
        .input("input", TensorType::new(DType::Int64, vec![2]))
        .unwrap();
    let output = graph.exp("output", input).unwrap();
    graph.set_output(output).unwrap();
    rust::capabilities().check(&graph).unwrap();
    assert!(rust::validate(&graph).is_err());
    assert!(rust::emit(&graph).is_err());
    assert!(rust::emit_unoptimized(&graph).is_err());
}

// verifies: REQ-RUST-002
#[test]
fn keyword_value_names_become_valid_identifiers() {
    let mut graph = Graph::new("keywords");
    let input = graph.input("type", f32_tensor(&[2])).unwrap();
    let output = graph.relu("where", input).unwrap();
    graph.set_output(output).unwrap();
    let code = rust::emit_unoptimized(&graph).unwrap();
    assert!(code.contains("type_: &[f32]"));
    assert!(code.contains("let where_ ="));
    let stdout = compile_and_run("keywords", &code, "run_keywords(&[-1.0, 2.0])");
    assert_eq!(stdout, "[0.0, 2.0]");
}

// verifies: REQ-RUST-005
#[test]
fn single_row_products_pack_only_private_full_panels() {
    for (m, k, n, packed) in [(1, 65, 96, true), (1, 65, 67, false), (2, 64, 64, false)] {
        let mut graph = Graph::new(format!("gemv_{m}_{k}_{n}"));
        let x = graph.input("x", f32_tensor(&[m, k])).unwrap();
        let w = constant(&mut graph, "weight", &[k, n], 0.1);
        let y = graph.matmul("product", x, w).unwrap();
        graph.set_output(y).unwrap();
        let uses_panel = |g: &Graph| rust::emit(g).unwrap().contains("= g0_ir_matrix_vector(");
        assert_eq!(uses_panel(&graph), packed);
        assert_emitted_matches_executor(graph.clone());
        graph.set_output(w).unwrap();
        assert!(!uses_panel(&graph));
    }
}

// verifies: REQ-NUM-015
// verifies: REQ-NUM-016
#[test]
fn matmul_widens_rounded_products_for_plain_batched_and_packed_weights() {
    for (batches, m, k, n) in [(1, 65, 5, 13), (2, 1, 5, 3), (1, 1, 64, 96)] {
        let name = format!("wide_{batches}_{m}_{k}_{n}");
        let mut graph = Graph::new(name.clone());
        let shape = |rows, cols| {
            if batches == 1 {
                vec![rows, cols]
            } else {
                vec![batches, rows, cols]
            }
        };
        let x = graph.input("x", f32_tensor(&shape(m, k))).unwrap();
        let mut data = vec![0.0f32; batches * m * k];
        for (i, row) in data.chunks_mut(k).enumerate() {
            // FP32 summation loses the 1. Multiplying in FP64 adds a spurious 1.
            row[..5].copy_from_slice(&[
                16_777_216.,
                (i + 1) as f32,
                -16_777_216.,
                4097.,
                -16_785_408.,
            ]);
        }
        let mut weights = vec![1.0; batches * k * n];
        for matrix in weights.chunks_mut(k * n) {
            for (j, weight) in matrix[n..2 * n].iter_mut().enumerate() {
                *weight = (j + 1) as f32;
            }
            matrix[3 * n..4 * n].fill(4097.);
        }
        let w = graph
            .constant_f32("w", f32_tensor(&shape(k, n)), weights)
            .unwrap();
        let y = graph.matmul("y", x, w).unwrap();
        graph.set_output(y).unwrap();
        let expected: Vec<_> = (0..batches * m * n)
            .map(|i| ((i / n + 1) * (i % n + 1)) as f32)
            .collect();
        let executor = ReferenceExecutor::new(graph.clone()).unwrap();
        assert_eq!(executor.execute_positional(&[&data]).unwrap(), expected);
        let code = rust::emit(&graph).unwrap();
        assert_eq!(code.contains("= g0_ir_matrix_vector("), n == 96);
        let call = format!("run_{name}(&{data:?})");
        assert_eq!(
            compile_and_run(&name, &code, &call),
            format!("{expected:?}")
        );
    }
}

// verifies: REQ-RUST-002
#[test]
fn generated_bindings_keep_distinct_values_and_owned_tuple_outputs() {
    let mut g = Graph::new("bindings");
    let a = g.input("a.b", f32_tensor(&[2])).unwrap();
    let b = g.input("a-b", f32_tensor(&[2])).unwrap();
    let c = g
        .input("unused_name", TensorType::new(DType::Bool, [1]))
        .unwrap();
    g.values[c.0].name = None;
    let sum = g.add("a_b", a, b).unwrap();
    g.outputs = vec![sum, c, a, sum];
    for emit in [rust::emit, rust::emit_unoptimized] {
        let code = emit(&g).unwrap();
        let actual = compile_and_run("bindings",&code,
            "{ let (mut x, flag, a, y) = run_bindings(&[1.,2.], &[3.,4.], &[true]); x[0] = 9.; (x, flag, a, y) }");
        assert_eq!(actual, "([9.0, 6.0], [true], [1.0, 2.0], [4.0, 6.0])");
    }
}

// verifies: REQ-RUST-003
#[test]
fn emission_schedules_dependencies_before_consumers() {
    let mut g = Graph::new("schedule");
    let x = g.input("x", f32_tensor(&[2])).unwrap();
    let y = g.relu("y", x).unwrap();
    let z = g.add("z", y, x).unwrap();
    g.set_output(z).unwrap();
    g.nodes.swap(1, 2);
    for (i, node) in g.nodes.iter_mut().enumerate() {
        node.id = g0_ir::NodeId(i);
        g.values[node.outputs[0].0].producer = Some(node.id);
    }
    g.validate().unwrap();
    assert_emitted_matches_executor(g);
}

// verifies: REQ-RUST-002
#[test]
fn generated_bindings_cannot_shadow_helpers_or_contain_invalid_unicode() {
    let mut graph = Graph::new("names");
    let a = graph.input("g0_ir_add", f32_tensor(&[2])).unwrap();
    let b = graph.input("x²", f32_tensor(&[2])).unwrap();
    let c = graph.add("value_g0_ir_add", a, b).unwrap();
    graph.set_output(c).unwrap();
    for emit in [rust::emit, rust::emit_unoptimized] {
        let code = emit(&graph).unwrap();
        assert_eq!(
            compile_and_run("names", &code, "run_names(&[1.,2.], &[3.,4.])"),
            "[4.0, 6.0]"
        );
    }
}

// verifies: REQ-RUST-010
#[test]
fn rust_emission_rejects_overflow_before_optimization() {
    for shape in [[usize::MAX, 2], [isize::MAX as usize / 4 + 1, 1]] {
        let mut graph = Graph::new("oversized");
        let input = graph.input("x", f32_tensor(&shape)).unwrap();
        graph.set_output(input).unwrap();
        for emit in [rust::emit, rust::emit_unoptimized] {
            assert!(emit(&graph).unwrap_err().to_string().contains("overflow"));
        }
        assert!(rust::validate(&graph)
            .unwrap_err()
            .to_string()
            .contains("overflow"));
        assert!(g0_ir::emitters::rust::emit_rust(&graph)
            .unwrap_err()
            .to_string()
            .contains("overflow"));
    }
}

// verifies: REQ-NUM-015
#[test]
fn generated_matmul_serial_and_parallel_match_scalar_bits() {
    let (m, k, n) = (65, 5, 9);
    let mut graph = Graph::new("parallel");
    let a = graph.input("a", f32_tensor(&[m, k])).unwrap();
    let b = graph.input("b", f32_tensor(&[k, n])).unwrap();
    let y = graph.matmul("y", a, b).unwrap();
    graph.set_output(y).unwrap();
    let left: Vec<f32> = (0..m)
        .flat_map(|i| [16_777_216., (i + 1) as f32, -16_777_216., 4097., -16785408.])
        .collect();
    let right: Vec<f32> = (0..k)
        .flat_map(|p| {
            (0..n).map(move |j| match p {
                1 => (j + 1) as f32,
                3 => 4097.,
                _ => 1.,
            })
        })
        .collect();
    let expected: Vec<u32> = left
        .chunks_exact(k)
        .flat_map(|row| {
            let right = &right;
            (0..n).map(move |j| {
                let sum = (0..k).fold(0.0f64, |sum, p| sum + (row[p] * right[p * n + j]) as f64);
                (sum as f32).to_bits()
            })
        })
        .collect();
    for emit in [rust::emit, rust::emit_unoptimized] {
        let code = emit(&graph).unwrap();
        let call = format!("{{ let a = {left:?}; let b = {right:?}; let expected = {expected:?}; for threads in [1,2] {{ let actual = g0_ir_matmul_with_threads(&a,&b,{m},{k},{n},threads); assert_eq!(actual.iter().map(|v| v.to_bits()).collect::<Vec<_>>(),expected); }} true }}");
        assert_eq!(compile_and_run("parallel", &code, &call), "true");
    }
}
