use g0_ir::emitters::dot;
use g0_ir::serialization::json;
use g0_ir::{DType, Graph, TensorType};
use std::fs;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!("=== 1. FRONTEND: Define MNIST Model Architecture (784 -> 128 -> 10) ===");
    let mut graph = Graph::new("mnist_mlp");

    // Input: Batch=1, Image=28x28 (784)
    let x = graph.input("x", TensorType::new(DType::Float32, vec![1, 784]))?;

    // Layer 1: Dense 784 -> 128
    let w1 = graph.constant("W1", TensorType::new(DType::Float32, vec![784, 128]))?;
    let b1 = graph.constant("b1", TensorType::new(DType::Float32, vec![128]))?;
    let z1_lin = graph.matmul("z1_mat", x, w1)?;
    let z1 = graph.add("z1", z1_lin, b1)?;
    let a1 = graph.relu("a1", z1)?;

    // Layer 2: Dense 128 -> 10 (Digits 0-9)
    let w2 = graph.constant("W2", TensorType::new(DType::Float32, vec![128, 10]))?;
    let b2 = graph.constant("b2", TensorType::new(DType::Float32, vec![10]))?;
    let z2_lin = graph.matmul("z2_mat", a1, w2)?;
    let z2 = graph.add("z2", z2_lin, b2)?;
    let y = graph.softmax("y", z2)?;

    graph.set_output(y)?;

    println!("[Frontend] Model built successfully.");

    println!("\n=== 2. MIDDLE-END: G0-IR Validation & Serialization ===");
    graph.validate()?;
    println!("[G0-IR] Topo & Shape validation PASSED.");

    let json_ir = json::to_json(&graph);
    fs::write("/tmp/mnist_model.g0-ir.json", &json_ir)?;
    println!("[G0-IR] Serialized to IR JSON -> /tmp/mnist_model.g0-ir.json");

    let dot_str = dot::to_dot(&graph);
    fs::write("/tmp/mnist_model.dot", &dot_str)?;
    println!("[G0-IR] Serialized to DOT Graph -> /tmp/mnist_model.dot");

    println!("\n=== 3. BACKEND: Core AI ===");
    println!(
        "[Core AI Backend] This structural example omits inline weights; add float32 data and run `g0-ir coreai` to create an .aimodel authoring script."
    );

    Ok(())
}
