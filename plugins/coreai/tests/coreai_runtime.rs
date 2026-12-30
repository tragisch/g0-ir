//! Runtime version 1 graphs: dynamic port dimensions, computed Reshape
//! targets and rejection of lowerings that need runtime extents.

use g0_ir::serialization::json;
use g0_ir::{BackendError, DType, Graph, RuntimeGraph, TensorType};
use g0_ir_coreai as coreai;

const TRANSFORMER: &str = include_str!("fixtures/dynamic-transformer-onnx.json");
const ATTENTION: &str = include_str!("../../../crates/g0-ir/tests/fixtures/runtime-attention.json");

/// Builds the envelope of a graph whose extent `9973` stands for `d0`.
/// `replacements` rewrite further literals of the serialized graph.
fn runtime(graph: &Graph, replacements: &[(&str, &str)]) -> RuntimeGraph {
    envelope(graph, replacements, r#"{"d0": {}}"#)
}

fn envelope(graph: &Graph, replacements: &[(&str, &str)], dimensions: &str) -> RuntimeGraph {
    let mut body = json::to_json(graph);
    for (from, to) in replacements {
        assert!(body.contains(from), "{from} not in {body}");
        body = body.replace(from, to);
    }
    let body = body.replace("9973", "\"d0\"");
    let envelope =
        format!(r#"{{"runtime_version": 1, "dimensions": {dimensions}, "graph": {body}}}"#);
    RuntimeGraph::from_json(&envelope).expect("runtime graph")
}

fn emit(model: &RuntimeGraph) -> Result<String, BackendError> {
    coreai::emit_runtime(model, false, |graph| Ok(graph.clone()))
}

fn input(graph: &mut Graph, shape: &[usize]) -> g0_ir::ValueId {
    graph
        .input("x", TensorType::new(DType::Float32, shape.to_vec()))
        .unwrap()
}

// verifies: REQ-COREAI-010
#[test]
fn the_profile_advertises_runtime_graphs() {
    assert_eq!(coreai::capabilities().runtime_versions, vec![1]);
    assert!(!coreai::capabilities().runtime_versions.contains(&2));
}

// verifies: REQ-COREAI-010
#[test]
fn symbolic_ports_are_dynamic_and_reshape_targets_are_computed() {
    for no_optimize in [false, true] {
        let model = RuntimeGraph::from_json(TRANSFORMER).unwrap();
        let code = coreai::emit_runtime(&model, no_optimize, |graph| Ok(graph.clone())).unwrap();
        assert_eq!(code.matches("TensorSpec([-1, -1, 8]").count(), 2, "{code}");
        // Four copy-zero Reshapes, each reading batch and sequence.
        assert_eq!(code.matches("coreai.reshape(").count(), 4);
        assert_eq!(code.matches("coreai.concat(").count(), 4);
        assert_eq!(code.matches("coreai.get_shape(").count(), 8);
        assert!(code.contains("np.array([2, 4], dtype=np.uint32)"));
        for probe in ["211", "223", "307", "311"] {
            assert!(
                !code
                    .split(|c: char| !c.is_ascii_digit() && c != '.')
                    .any(|t| t == probe),
                "probe extent {probe} reached the code"
            );
        }
    }
    let attention = emit(&RuntimeGraph::from_json(ATTENTION).unwrap()).unwrap();
    assert_eq!(attention.matches("TensorSpec([-1, -1, 4]").count(), 3);
}

// verifies: REQ-COREAI-010
#[test]
fn fixed_runtime_graphs_emit_their_specialization() {
    let mut graph = Graph::new("fixed");
    let x = input(&mut graph, &[2, 3, 4]);
    let y = graph.reshape("r", x, vec![2, 3, 2, 2]).unwrap();
    let y = graph.relu("y", y).unwrap();
    graph.set_output(y).unwrap();
    let model = envelope(&graph, &[], "{}");
    let specialized = model.specialize(&[vec![2, 3, 4]]).unwrap();
    assert_eq!(emit(&model).unwrap(), coreai::emit(&specialized).unwrap());
    let unoptimized = coreai::emit_runtime(&model, true, |graph| Ok(graph.clone())).unwrap();
    assert_eq!(unoptimized, coreai::emit_unoptimized(&specialized).unwrap());
    assert!(!unoptimized.contains("-1"));
}

fn rejected(model: &RuntimeGraph, operation: &str) {
    let error = emit(model).unwrap_err().to_string();
    // Either the lowering reads a runtime extent or the core has no runtime
    // shape rule for the operation; both reject before any code is written.
    assert!(
        error.contains(operation)
            && (error.contains("needs runtime extents") || error.contains("no runtime shape rule")),
        "{error}"
    );
}

// verifies: REQ-COREAI-010
#[test]
fn lowerings_that_read_runtime_extents_are_rejected() {
    // Slice to the end of a runtime axis.
    let mut graph = Graph::new("slice");
    let x = input(&mut graph, &[9973, 8]);
    let y = graph
        .slice("y", x, vec![1], vec![i64::MAX], Some(vec![0]), None)
        .unwrap();
    graph.set_output(y).unwrap();
    rejected(&runtime(&graph, &[("9972", "\"d0 - 1\"")]), "Slice");

    // Pad of a runtime axis.
    let mut graph = Graph::new("pad");
    let x = input(&mut graph, &[9973, 8]);
    let y = graph.pad("y", x, vec![1, 0, 1, 0], 0.0).unwrap();
    graph.set_output(y).unwrap();
    rejected(&runtime(&graph, &[("9975", "\"d0 + 2\"")]), "Pad");

    // Reshape with an inferred extent beside a runtime one.
    let mut graph = Graph::new("flatten");
    let x = input(&mut graph, &[9973, 8]);
    let y = graph.reshape("y", x, vec![79784]).unwrap();
    graph.set_output(y).unwrap();
    rejected(
        &runtime(
            &graph,
            &[
                (
                    "\"attributes\":{\"shape\":[79784]}",
                    "\"attributes\":{\"shape\":[-1],\"reshape_mode\":\"copy_zero\"}",
                ),
                ("79784", "\"d0 * 8\""),
            ],
        ),
        "Reshape",
    );

    // Expand of a runtime axis from extent 1.
    let mut graph = Graph::new("expand");
    let x = input(&mut graph, &[9973, 1]);
    let y = graph.expand("y", x, vec![9973, 8]).unwrap();
    graph.set_output(y).unwrap();
    rejected(&runtime(&graph, &[]), "Expand");

    // Padded max pooling over runtime spatial axes; runtime dimension
    // expressions have no division, so the window keeps the extent.
    let mut graph = Graph::new("pool");
    let x = input(&mut graph, &[1, 1, 9973, 9973]);
    let y = graph
        .max_pool2d("y", x, [3, 3], [1, 1], [1, 1, 1, 1])
        .unwrap();
    graph.set_output(y).unwrap();
    rejected(&runtime(&graph, &[]), "MaxPool2D");
}
