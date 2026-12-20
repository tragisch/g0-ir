#[path = "support/cli.rs"]
mod cli;
use cli::{run_cli, run_cli_no_input};
#[path = "support/external.rs"]
mod external;
use external::{external_graph, temp_directory};

use std::fs;

use g0_ir::emitters::vex;
use g0_ir::serialization::json;
use g0_ir::{DType, Graph, TensorType};

const INVALID_MATMUL_SHAPE_JSON: &str = include_str!("fixtures/invalid_matmul_shape.g0-ir.json");
const EXECUTION_MLP_JSON: &str = include_str!("fixtures/execution_mlp.g0-ir.json");

#[test]
fn vex_export_preserves_parallel_inputs_and_escapes_dot() {
    let mut graph = Graph::new("Größe \"A\"");
    let input = graph
        .input("x\\a\n\"b\"", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let sum = graph.add("sum", input, input).unwrap();
    graph.set_output(sum).unwrap();
    let bytes = vex::to_vex(&graph).unwrap();
    let length = u32::from_le_bytes(bytes[24..28].try_into().unwrap()) as usize;
    let dot = std::str::from_utf8(&bytes[28..28 + length]).unwrap();
    assert!(dot.starts_with("digraph \"Größe \\\"A\\\"\""));
    assert!(dot.contains("x\\\\a\\n\\\"b\\\""));
    assert_eq!(dot.matches("n0 -> n1").count(), 2);
    assert!(dot.contains("n1 -> n2"));
    assert!(dot.contains("\"tensor\"=\"float32[2]\""));
    assert!(dot.contains("\"op\"=\"Output\""));
}

#[test]
fn vex_cli_writes_binary_only_after_validation() {
    let file = std::env::temp_dir().join(format!("g0-ir-{}.vex", std::process::id()));
    let args = ["vex", "graph.json", "--out", file.to_str().unwrap()];
    assert_eq!(run_cli(args, EXECUTION_MLP_JSON).unwrap(), "");
    let bytes = fs::read(&file).unwrap();
    let graph = json::from_json(EXECUTION_MLP_JSON).unwrap();
    assert_eq!(bytes, vex::to_vex(&graph).unwrap());
    assert!(bytes.starts_with(b"VEXDOC\r\n"));
    assert!(run_cli(args, INVALID_MATMUL_SHAPE_JSON).is_err());
    assert_eq!(fs::read(&file).unwrap(), bytes);
    fs::remove_file(file).unwrap();
    assert!(run_cli_no_input(["vex", "graph.json"])
        .unwrap_err()
        .contains("--out"));
}

// verifies: REQ-DOT-001
// verifies: REQ-DOT-002
// verifies: REQ-VEX-001
// verifies: REQ-VEX-002
#[test]
fn visualization_keeps_repeated_ports_and_output_identity() {
    let mut graph = Graph::new("3 x");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [2]))
        .unwrap();
    let y = graph.add("a\\b\n\"c\"", x, x).unwrap();
    graph.set_output(y).unwrap();
    let dot = g0_ir::emitters::dot::to_dot(&graph);
    assert!(dot.starts_with("digraph _3_x {\n  rankdir=LR;"));
    assert!(dot.contains(r#"n1 [shape=box,label="a\\b\n\"c\"\nAdd"]"#));
    assert_eq!(
        dot.matches(r#"n0 -> n1 [label="x: float32[2]"]"#).count(),
        2
    );
    assert!(dot.contains("out1 [shape=doublecircle"));
    assert!(dot.contains("n1 -> out1;"));
    graph.name = "Graph".into();
    assert!(g0_ir::emitters::dot::to_dot(&graph).starts_with("digraph _Graph "));

    let doc = g0_ir::emitters::vex::to_vex(&graph).unwrap();
    let end = 28 + u32::from_le_bytes(doc[24..28].try_into().unwrap()) as usize;
    let source = std::str::from_utf8(&doc[28..end]).unwrap();
    for port in [0, 1] {
        assert!(source
            .lines()
            .any(|line| line.contains(&format!("n0 -> n1 [id=\"e{port}\""))
                && line.contains(&format!("\"input_port\"=\"{port}\""))
                && line.contains("\"tensor_name\"=\"v0:x\"")));
    }
    // Read the three layout records independently of the writer.
    let mut layout = &doc[end + 38..]; // bounds and empty graph attributes
    let count = |bytes: &mut &[u8]| {
        let n = u32::from_le_bytes(bytes[..4].try_into().unwrap()) as usize;
        *bytes = &bytes[4..];
        n
    };
    assert_eq!(count(&mut layout), 3);
    for (id, y) in [("n0", 352.), ("n1", 200.), ("n2", 48.)] {
        let len = count(&mut layout);
        assert_eq!(&layout[..len], id.as_bytes());
        layout = &layout[len..];
        for _ in 0..2 * count(&mut layout) {
            let len = count(&mut layout);
            layout = &layout[len..];
        }
        assert_eq!(f64::from_le_bytes(layout[8..16].try_into().unwrap()), y);
        layout = &layout[34..];
    }
    assert_eq!(count(&mut layout), 3);
}

// verifies: REQ-DOT-003
// verifies: REQ-VEX-005
#[test]
fn visualization_needs_no_weight_package() {
    let dir = temp_directory("visualization");
    let (mut graph, _, _) = external_graph(&dir, 2);
    fs::remove_dir_all(dir).unwrap();
    let args = ["dot".into(), "graph.json".into()];
    let dot = g0_ir::cli::run_with_loader(&args, |_| Ok(json::to_json(&graph))).unwrap();
    assert!(dot.contains("weights: float32[2,2]"));
    assert!(!dot.contains("model.girw"));
    let doc = g0_ir::emitters::vex::to_vex(&graph).unwrap();
    let end = 28 + u32::from_le_bytes(doc[24..28].try_into().unwrap()) as usize;
    let source = std::str::from_utf8(&doc[28..end]).unwrap();
    assert_eq!(
        source.matches("\"storage\"=\"external float32\"").count(),
        2
    );
    assert!(source.contains("\"nn_category\"=\"linear\""));
    assert!(source.contains("\"output_shape\"=\"float32[1, 2]\""));
    assert!(!doc.windows(10).any(|s| s == b"model.girw"));
    graph.values[0].tensor.shape = vec![1, 3];
    assert!(g0_ir::cli::run_with_loader(&args, |_| Ok(json::to_json(&graph))).is_err());
}
