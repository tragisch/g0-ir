//! An editable, self-contained view of the graph. Weight payloads stay in G0-IR.

use crate::validation::{format_validation_error, topological_order};
use crate::{Graph, Operation, Quantization, TensorData, Value};
use vex_format::{Attributes, Edge, Node};

/// Validate and render one inference step as a native VeX v2 document.
pub fn to_vex(graph: &Graph) -> Result<Vec<u8>, String> {
    let describe = |error| format_validation_error(graph, &error);
    graph.validate().map_err(describe)?;
    // Measure height from the sinks. This keeps weights next to their first
    // consumer instead of putting every constant in the input row.
    let mut ranks = vec![1; graph.nodes.len()];
    for id in topological_order(graph)
        .map_err(describe)?
        .into_iter()
        .rev()
    {
        for input in &graph.nodes[id.0].inputs {
            if let Some(from) = graph.values[input.0].producer {
                ranks[from.0] = ranks[from.0].max(ranks[id.0] + 1);
            }
        }
    }

    // Keep graph node indices stable even when storage order differs from
    // execution order. Each graph output gets a separate terminal.
    let mut nodes = Vec::new();
    let mut connections = Vec::new();
    for node in &graph.nodes {
        let output = &graph.values[node.outputs[0].0];
        let mut view = network_node(node.operation.as_str(), node.name.as_deref(), output);
        if !node.attributes.is_empty() {
            let mut json = String::new();
            crate::serialization::json::write_attribute_map(&mut json, &node.attributes);
            view.attributes.insert("g0_ir_attributes".into(), json);
        }
        nodes.push(view);
        for (port, id) in node.inputs.iter().enumerate() {
            connections.push((*id, node.id.0, port, node.inputs.len()));
        }
    }
    for id in &graph.outputs {
        let value = &graph.values[id.0];
        let to = nodes.len();
        nodes.push(network_node("Output", value.name.as_deref(), value));
        ranks.push(value.producer.map_or(0, |from| ranks[from.0] - 1));
        connections.push((*id, to, 0, 1));
    }

    place_layers(graph, &mut nodes, &ranks);
    let mut edges = Vec::new();
    for (id, to, port, count) in connections {
        let value = &graph.values[id.0];
        let Some(from) = value.producer else { continue };
        let source = &nodes[from.0];
        let target = &nodes[to];
        let [x, y] = source.center;
        let y = y - source.size[1] / 2.0;
        // Separate input ports also distinguish repeated uses such as x + x.
        let u = target.center[0] + target.size[0] * ((port + 1) as f64 / (count + 1) as f64 - 0.5);
        let v = target.center[1] + target.size[1] / 2.0;
        let mid = (y + v) / 2.0;
        let tensor = tensor_type(value);
        let name = value.name.as_deref().unwrap_or_default();
        edges.push(Edge {
            from: from.0,
            to,
            attributes: Attributes::from([
                ("label".into(), tensor.clone()),
                ("tensor".into(), tensor),
                ("tensor_name".into(), format!("v{}:{name}", id.0)),
                ("input_port".into(), port.to_string()),
            ]),
            curve: [[x, y], [x, mid], [u, mid], [u, v]],
        });
    }
    vex_format::encode_network(&graph.name, &nodes, &edges).map_err(|error| error.to_string())
}

fn place_layers(graph: &Graph, nodes: &mut [Node], ranks: &[usize]) {
    const GAP: f64 = 48.0;
    let mut widths = vec![0.0; ranks.iter().max().copied().unwrap_or(0) + 1];
    for (node, &rank) in nodes.iter().zip(ranks) {
        widths[rank] += node.size[0] + GAP;
    }
    let widest = widths.iter().copied().fold(0.0, f64::max);
    for width in &mut widths {
        *width = (widest - *width + GAP) / 2.0;
    }
    // Place siblings in operand order to avoid crossing the incoming edges.
    let producers = graph
        .nodes
        .iter()
        .flat_map(|node| &node.inputs)
        .filter_map(|id| graph.values[id.0].producer.map(|producer| producer.0));
    let mut placed = vec![false; nodes.len()];
    for i in producers.chain(0..nodes.len()) {
        if placed[i] {
            continue;
        }
        placed[i] = true;
        let node = &mut nodes[i];
        let rank = ranks[i];
        node.center = [
            widths[rank] + node.size[0] / 2.0,
            48.0 + 152.0 * rank as f64,
        ];
        widths[rank] += node.size[0] + GAP;
    }
}

fn tensor_type(value: &Value) -> String {
    let tensor = &value.tensor;
    let mut label = format!("{}{:?}", tensor.dtype, tensor.shape);
    if let Some(Quantization::Linear(q)) = &tensor.quantization {
        label.push_str(&format!(
            " {} {}",
            q.storage_dtype.as_str(),
            q.scheme.as_str()
        ));
    }
    label
}

fn network_node(op: &str, name: Option<&str>, output: &Value) -> Node {
    let (category, fill) = match op {
        "Input" => ("input", "#D8F3DC"),
        "Output" => ("output", "#E9ECEF"),
        "Constant" => ("constant", "#F1F3F5"),
        "Conv2D" => ("conv", "#D0E8FF"),
        "MatMul" => ("linear", "#DCE6FF"),
        "MaxPool2D" | "AveragePool2D" => ("pool", "#C5F6FA"),
        "BatchNorm2D" | "LayerNorm" | "RMSNorm" => ("norm", "#FFF3BF"),
        "ReLU" | "GELU" | "SiLU" | "Sigmoid" | "Tanh" => ("activation", "#FFE3E3"),
        "Softmax" | "MaskedSoftmax" => ("attention", "#F3D9FA"),
        "Add" | "Sub" | "Mul" | "Div" | "Concat" => ("merge", "#EBFBEE"),
        _ => ("tensor", "#E7F5FF"),
    };
    let name = name.unwrap_or_default();
    let label = if name.is_empty() || name.eq_ignore_ascii_case(op) {
        op.to_string()
    } else {
        format!("{op}\n{name}")
    };
    let width = label
        .lines()
        .map(|line| line.chars().count())
        .max()
        .unwrap_or(0);
    let mut attributes = Attributes::from([
        ("op".into(), op.into()),
        ("nn_category".into(), category.into()),
        ("nn_name".into(), name.into()),
        ("label".into(), label),
        ("shape".into(), "box".into()),
        ("style".into(), "rounded,filled".into()),
        ("fillcolor".into(), fill.into()),
        ("fontcolor".into(), "#212529".into()),
        ("output_shape".into(), tensor_type(output)),
    ]);
    if op == Operation::Constant.as_str() {
        let storage = match &output.data {
            Some(TensorData::External(data)) => format!("external {}", data.storage_dtype),
            Some(_) => "inline".into(),
            None => "unspecified".into(),
        };
        attributes.insert("storage".into(), storage);
    }
    Node {
        attributes,
        center: [0.0; 2],
        size: [(width as f64 * 8.0 + 32.0).max(168.0), 64.0],
    }
}
