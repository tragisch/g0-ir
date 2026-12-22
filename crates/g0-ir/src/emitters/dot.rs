//! Graphviz DOT export for inspecting a graph's nodes and typed edges.
//!
//! Validate the graph before calling [`to_dot`]. The output can be rendered by
//! Graphviz; constant tensor payloads are omitted.

use crate::graph::{Graph, ValueId};

pub fn to_dot(graph: &Graph) -> String {
    let mut dot = String::new();
    dot.push_str("digraph ");
    dot.push_str(&dot_id(&graph.name));
    dot.push_str(" {\n");
    dot.push_str("  rankdir=LR;\n");

    for node in &graph.nodes {
        let label = match &node.name {
            Some(name) => format!("{}\\n{}", escape_label(name), node.operation),
            None => node.operation.to_string(),
        };
        dot.push_str(&format!(
            "  n{} [shape=box,label=\"{}\"];\n",
            node.id.0, label
        ));
    }

    for node in &graph.nodes {
        for input in &node.inputs {
            if let Some(producer) = graph.values[input.0].producer {
                dot.push_str(&format!(
                    "  n{} -> n{} [label=\"{}\"];\n",
                    producer.0,
                    node.id.0,
                    value_label(graph, *input)
                ));
            }
        }
    }

    for output in &graph.outputs {
        dot.push_str(&format!(
            "  out{} [shape=doublecircle,label=\"{}\"];\n",
            output.0,
            value_label(graph, *output)
        ));
        if let Some(producer) = graph.values[output.0].producer {
            dot.push_str(&format!("  n{} -> out{};\n", producer.0, output.0));
        }
    }

    dot.push_str("}\n");
    dot
}

fn value_label(graph: &Graph, value: ValueId) -> String {
    let value = &graph.values[value.0];
    let name = value.name.as_deref().unwrap_or("value");
    let shape = value
        .tensor
        .shape
        .iter()
        .map(usize::to_string)
        .collect::<Vec<_>>()
        .join(",");
    escape_label(&format!("{name}: {}[{shape}]", value.tensor.dtype))
}

fn dot_id(input: &str) -> String {
    let mut id = input
        .chars()
        .map(|ch| if ch.is_ascii_alphanumeric() { ch } else { '_' })
        .collect::<String>();
    if id.is_empty()
        || id.starts_with(|ch: char| ch.is_ascii_digit())
        || matches!(
            id.to_ascii_lowercase().as_str(),
            "strict" | "graph" | "digraph" | "node" | "edge" | "subgraph"
        )
    {
        id.insert(0, '_');
    }
    id
}

fn escape_label(input: &str) -> String {
    input
        .replace('\\', "\\\\")
        .replace('"', "\\\"")
        .replace(['\r', '\n'], "\\n")
}
