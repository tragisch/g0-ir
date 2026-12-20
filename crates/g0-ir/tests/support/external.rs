use std::fs;
use std::path::{Path, PathBuf};

use g0_ir::{DType, Graph, TensorType, WeightPackageBuilder, WeightStorageDType};

pub fn temp_directory(label: &str) -> PathBuf {
    let directory = std::env::temp_dir().join(format!(
        "g0_ir_external_weights_{label}_{}",
        std::process::id()
    ));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    directory
}

fn float_bytes(values: &[f32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// `input[1, rows] x weights[rows, 2] + bias[2]` with both constants external.
pub fn external_graph(directory: &Path, rows: usize) -> (Graph, Vec<f32>, Vec<f32>) {
    let weights = (0..rows * 2)
        .map(|index| ((index * 3 + 1) % 7) as f32 * 0.125 - 0.25)
        .collect::<Vec<_>>();
    let bias = vec![0.5, -1.5];

    let mut builder = WeightPackageBuilder::new();
    builder
        .add(
            "weights",
            WeightStorageDType::Float32,
            weights.len(),
            float_bytes(&weights),
        )
        .unwrap();
    builder
        .add(
            "bias",
            WeightStorageDType::Float32,
            bias.len(),
            float_bytes(&bias),
        )
        .unwrap();
    let mut references = builder.write_to(directory.join("model.girw")).unwrap();
    // Store the package relative to the weights directory, as a portable
    // graph would, so the resolver's root decides where it is found.
    for reference in &mut references {
        reference.package = "model.girw".to_string();
    }
    let bias_reference = references.pop().unwrap();
    let weights_reference = references.pop().unwrap();

    let mut graph = Graph::new("external_linear");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![1, rows]))
        .unwrap();
    let weights_value = graph
        .constant_external(
            "weights",
            TensorType::new(DType::Float32, vec![rows, 2]),
            weights_reference,
        )
        .unwrap();
    let bias_value = graph
        .constant_external(
            "bias",
            TensorType::new(DType::Float32, vec![2]),
            bias_reference,
        )
        .unwrap();
    let linear = graph.matmul("linear", input, weights_value).unwrap();
    let output = graph.add("output", linear, bias_value).unwrap();
    graph.set_output(output).unwrap();
    (graph, weights, bias)
}
