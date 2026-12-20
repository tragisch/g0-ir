// Consumer authored against crates/g0-ir/spec/g0-ir-json.md and docs/specifications/operations.md.
// A signed pair of readings is doubled, then clipped at zero. Output order
// is deliberately different from node order. No graph builders or test fixtures.
use g0_ir::{
    ReferenceExecutor, TensorValue, backends, optimizer, serialization::json, validation,
};

const DOCUMENT: &str = r#"{
  "format_version":4,"opset_version":1,"name":"two_readings","metadata":{},
  "inputs":[0],"outputs":[2,1],
  "values":[
    {"id":0,"name":"reading","producer":0,"tensor":{"dtype":"float32","shape":[2],"layout":null,"quantization":null,"name":"reading"},"data":null},
    {"id":1,"name":"doubled","producer":1,"tensor":{"dtype":"float32","shape":[2],"layout":null,"quantization":null,"name":"doubled"},"data":null},
    {"id":2,"name":"clipped","producer":2,"tensor":{"dtype":"float32","shape":[2],"layout":null,"quantization":null,"name":"clipped"},"data":null}
  ],
  "nodes":[
    {"id":0,"name":"reading","operation":"Input","inputs":[],"outputs":[0],"attributes":{},"metadata":{}},
    {"id":1,"name":"doubled","operation":"Add","inputs":[0,0],"outputs":[1],"attributes":{},"metadata":{}},
    {"id":2,"name":"clipped","operation":"ReLU","inputs":[1],"outputs":[2],"attributes":{},"metadata":{}}
  ]
}"#;

fn main() {
    let graph = json::from_json(DOCUMENT).unwrap();
    validation::validate_graph(&graph).unwrap();
    let canonical = json::to_json(&graph);
    let restored = json::from_json(&canonical).unwrap();
    assert_eq!(json::to_json(&restored), canonical);
    for graph in [restored.clone(), optimizer::optimize(&restored).unwrap()] {
        backends::rust::emit_unoptimized(&graph).unwrap();
        let executor = ReferenceExecutor::new(graph).unwrap();
        for (input, expected) in [
            (vec![-3.0, 4.0], [vec![0.0, 8.0], vec![-6.0, 8.0]]),
            (vec![5.0, -2.0], [vec![10.0, 0.0], vec![10.0, -4.0]]),
        ] {
            let outputs = executor
                .execute_typed_outputs(&[("reading", TensorValue::F32(input))])
                .unwrap();
            assert_eq!(outputs, expected.map(TensorValue::F32));
        }
    }
}
