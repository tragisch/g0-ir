use g0_ir::{
    backends, cli, graph::Graph, optimizer, plugin, serialization::json, types::DType, validation,
    weights::WeightPackageBuilder, ReferenceExecutor, TensorType, TensorValue,
};

fn main() {
    let _: fn() -> i32 = cli::run;
    let _ = WeightPackageBuilder::new();
    assert_eq!(plugin::PROTOCOL_VERSION, "1");
    assert_eq!((json::FORMAT_VERSION, json::PROFILE_VERSION), (4, 1));
    assert_eq!(json::READABLE_FORMAT_VERSIONS, [1, 2, 3, 4]);
    let mut graph = Graph::new("consumer");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [2]))
        .unwrap();
    let y = graph.relu("y", x).unwrap();
    graph.set_output(y).unwrap();
    let graph = json::from_json(&json::to_json(&graph)).unwrap();
    validation::validate_graph(&graph).unwrap();
    let graph = optimizer::optimize(&graph).unwrap();
    backends::rust::emit(&graph).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();
    let out = executor
        .execute_typed_outputs(&[("x", TensorValue::F32(vec![-1., 2.]))])
        .unwrap();
    match &out[0] {
        TensorValue::F32(values) => assert_eq!(values, &[0., 2.]),
        other => panic!("unexpected output {other:?}"),
    }
}
