//! The reference executor emulates `bfloat16` and `float16` tensors: results
//! are computed in f32 and rounded to the tensor type after every operation.

use std::fs;
use std::path::{Path, PathBuf};

use g0_ir::halfprec::{bf16_to_f32, f16_to_f32, f32_to_bf16, f32_to_f16, round_bf16, round_f16};
use g0_ir::{
    DType, FileWeightResolver, Graph, ReferenceExecutor, TensorType, WeightPackageBuilder,
    WeightStorageDType,
};

fn temp_directory(label: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!("g0_ir_half_{label}_{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

fn half_bytes(dtype: &WeightStorageDType, values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| match dtype {
            WeightStorageDType::BFloat16 => f32_to_bf16(*value).to_le_bytes(),
            _ => f32_to_f16(*value).to_le_bytes(),
        })
        .collect()
}

/// `relu(input[1, 3] x weights[3, 2] + bias[2])` with 16-bit weights stored in
/// a package; returns the graph and the stored (already rounded) constants.
fn dense_graph(
    directory: &Path,
    dtype: DType,
    storage: WeightStorageDType,
) -> (Graph, Vec<f32>, Vec<f32>) {
    let round: fn(f32) -> f32 = if dtype == DType::BFloat16 {
        round_bf16
    } else {
        round_f16
    };
    let weights = [0.1f32, -0.2, 0.3, 0.7, -1.1, 0.45].map(round).to_vec();
    let bias = [0.05f32, -0.3].map(round).to_vec();

    let mut builder = WeightPackageBuilder::new();
    builder
        .add(
            "weights",
            storage.clone(),
            6,
            half_bytes(&storage, &weights),
        )
        .unwrap();
    builder
        .add("bias", storage.clone(), 2, half_bytes(&storage, &bias))
        .unwrap();
    let mut references = builder.write_to(directory.join("model.girw")).unwrap();
    for reference in &mut references {
        reference.package = "model.girw".to_string();
    }
    let bias_reference = references.pop().unwrap();
    let weights_reference = references.pop().unwrap();

    let mut graph = Graph::new("half_dense");
    let input = graph
        .input("input", TensorType::new(dtype.clone(), vec![1, 3]))
        .unwrap();
    let weights_value = graph
        .constant_external(
            "weights",
            TensorType::new(dtype.clone(), vec![3, 2]),
            weights_reference,
        )
        .unwrap();
    let bias_value = graph
        .constant_external("bias", TensorType::new(dtype, vec![2]), bias_reference)
        .unwrap();
    let linear = graph.matmul("linear", input, weights_value).unwrap();
    let sum = graph.add("sum", linear, bias_value).unwrap();
    let output = graph.relu("output", sum).unwrap();
    graph.set_output(output).unwrap();
    (graph, weights, bias)
}

fn check_dense(dtype: DType, storage: WeightStorageDType, round: fn(f32) -> f32) {
    let directory = temp_directory(&format!("{dtype:?}"));
    let (graph, weights, bias) = dense_graph(&directory, dtype, storage);
    graph.validate().unwrap();
    let executor =
        ReferenceExecutor::new_with_resolver(graph, FileWeightResolver::new(&directory)).unwrap();

    let input = [0.3f32, -0.6, 1.25].map(round);
    let actual = executor.execute(&[("input", &input)]).unwrap();

    // The same computation by hand: f32 arithmetic, rounded after each step.
    let expected = (0..2)
        .map(|column| {
            let linear = round(
                (0..3)
                    .map(|row| input[row] * weights[row * 2 + column])
                    .sum::<f32>(),
            );
            round((round(linear + bias[column])).max(0.0))
        })
        .collect::<Vec<_>>();
    assert_eq!(actual, expected);
    // The output sits on the 16-bit grid.
    for value in &actual {
        assert_eq!(*value, round(*value));
    }
    fs::remove_dir_all(directory).unwrap();
}

// verifies: REQ-NUM-004
#[test]
fn bfloat16_graph_rounds_after_every_operation() {
    check_dense(DType::BFloat16, WeightStorageDType::BFloat16, round_bf16);
}

// verifies: REQ-NUM-004
#[test]
fn float16_graph_rounds_after_every_operation() {
    check_dense(DType::Float16, WeightStorageDType::Float16, round_f16);
}

// clarifies: REQ-NUM-004
#[test]
fn bfloat16_differs_from_float32_where_rounding_matters() {
    let directory = temp_directory("diff");
    let (bf16_graph, weights, bias) =
        dense_graph(&directory, DType::BFloat16, WeightStorageDType::BFloat16);
    let executor =
        ReferenceExecutor::new_with_resolver(bf16_graph, FileWeightResolver::new(&directory))
            .unwrap();
    // 1/3 is not representable in bf16; the input is rounded on entry.
    let input = [1.0f32 / 3.0, 0.7, -0.9];
    let actual = executor.execute(&[("input", &input)]).unwrap();
    let exact = (0..2)
        .map(|column| {
            ((0..3)
                .map(|row| input[row] * weights[row * 2 + column])
                .sum::<f32>()
                + bias[column])
                .max(0.0)
        })
        .collect::<Vec<_>>();
    assert!(actual.iter().zip(&exact).any(|(a, e)| a != e));
    for (a, e) in actual.iter().zip(&exact) {
        assert!((a - e).abs() <= 0.02, "{a} vs {e}");
    }
    fs::remove_dir_all(directory).unwrap();
}

// clarifies: REQ-NUM-004
#[test]
fn cast_between_float32_and_bfloat16_rounds() {
    let mut graph = Graph::new("cast");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![1, 3]))
        .unwrap();
    let half = graph.cast("half", input, DType::BFloat16).unwrap();
    let back = graph.cast("back", half, DType::Float32).unwrap();
    graph.set_output(back).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();
    let values = [1.0f32 / 3.0, 100.1, -0.0001234];
    let actual = executor.execute(&[("input", &values)]).unwrap();
    assert_eq!(actual, values.map(round_bf16).to_vec());
    assert_ne!(actual[0], values[0]);
    assert_eq!(f16_to_f32(f32_to_f16(1.0)), 1.0);
    assert_eq!(bf16_to_f32(f32_to_bf16(1.0)), 1.0);
}

// verifies: REQ-NUM-004
#[test]
fn half_ulp_is_lost_on_entry_and_after_each_addition() {
    for (dtype, half_ulp) in [
        (DType::Float16, 2f32.powi(-11)),
        (DType::BFloat16, 2f32.powi(-8)),
    ] {
        let mut g = Graph::new("ties");
        let t = TensorType::new(dtype, []);
        let x = g.input("x", t.clone()).unwrap();
        let h = g.input("h", t).unwrap();
        let a = g.add("a", x, h).unwrap();
        let b = g.add("b", a, h).unwrap();
        g.outputs = vec![x, a, b];
        let e = ReferenceExecutor::new(g).unwrap();
        assert_eq!(
            e.execute_outputs_positional(&[&[1. + half_ulp], &[half_ulp]])
                .unwrap(),
            [vec![1.], vec![1.], vec![1.]]
        );
    }
}
