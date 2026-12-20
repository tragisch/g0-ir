use g0_ir::emitters::dot;
use g0_ir::serialization::json;
use g0_ir::{DType, Graph, TensorType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new("mlp");

    let x = graph.input("x", TensorType::new(DType::Float32, vec![1, 784]))?;
    let w1 = graph.constant("W1", TensorType::new(DType::Float32, vec![784, 128]))?;
    let b1 = graph.constant("b1", TensorType::new(DType::Float32, vec![128]))?;

    let z1_linear = graph.matmul("z1_linear", x, w1)?;
    let z1 = graph.add("z1", z1_linear, b1)?;
    let a1 = graph.relu("a1", z1)?;
    let y = graph.softmax("y", a1)?;
    graph.set_output(y)?;
    graph.validate()?;

    println!("JSON:");
    println!("{}", json::to_json(&graph));
    println!();
    println!("DOT:");
    println!("{}", dot::to_dot(&graph));

    Ok(())
}
