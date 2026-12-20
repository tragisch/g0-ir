use g0_ir::backends::rust;
use g0_ir::{DType, Graph, TensorType};

// clarifies: REQ-CAP-008
#[test]
fn backends_remove_dead_and_identity_operations_before_lowering() {
    let mut graph = Graph::new("backend_optimized");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let reshaped = graph.reshape("reshaped", input, vec![2, 3]).unwrap();
    let dead = graph.relu("dead", input).unwrap();
    graph.set_output(reshaped).unwrap();

    let rust_code = rust::emit(&graph).unwrap();
    assert!(!rust_code.contains("value.max(0.0)"));
    assert!(rust_code.contains("    input.to_vec()\n}"));
    assert!(graph.tensor(dead).is_ok());
}

// clarifies: REQ-OPT-006
#[test]
fn backend_lowering_folds_constant_ops_before_lowering() {
    let mut graph = Graph::new("backend_constant");
    let input = graph
        .constant_f32(
            "input",
            TensorType::new(DType::Float32, vec![2]),
            vec![1.0, -2.0],
        )
        .unwrap();
    let output = graph.neg("output", input).unwrap();
    graph.set_output(output).unwrap();

    let unoptimized_rust = rust::emit_unoptimized(&graph).unwrap();
    assert!(unoptimized_rust.contains("-value"));
    let optimized_rust = rust::emit(&graph).unwrap();
    assert!(optimized_rust.contains("-1.0f32"));
    assert!(optimized_rust.contains("2.0f32"));
}
