//! The NaN-preserving ReLU that the ONNX importer writes as
//! `Where(Less(x, 0), 0, x)`. ONNX `Relu` keeps NaN, G0-IR `ReLU` maps it to
//! zero. The profile admits `Less`, `Where` and `bool` only in this form; the
//! plugin replaces the pair by one `ReLU` node marked with [`MARKER`] and runs
//! it with a kernel that keeps NaN.
//!
//! The importer also writes a public ONNX `Identity` as `Where(c, x, x)` with
//! a constant scalar `bool` condition. Both branches are `x`, so the plugin
//! replaces it by a `Reshape` of `x` to its own shape, a copy.

use std::borrow::Cow;

use g0_ir::{AttributeValue, BackendError, DType, Graph, NodeId, Operation, TensorData, ValueId};

use crate::error;

/// Node metadata of a `ReLU` that keeps NaN, in prepared graphs of this plugin.
pub const MARKER: (&str, &str) = ("g0_ir_cubecl.relu", "nan_preserving");

const FORM: &str = "Less and Where are supported only as the NaN-preserving ReLU \
                    Where(Less(x, 0), 0, x) with a scalar float32 zero, or as the \
                    identity Where(c, x, x) with a constant scalar bool c";

/// Whether `node` is a `ReLU` that keeps NaN.
pub fn keeps_nan(node: &g0_ir::Node) -> bool {
    node.operation == Operation::ReLU
        && node.metadata.get(MARKER.0).map(String::as_str) == Some(MARKER.1)
}

struct Match {
    /// The node of the condition: `Less` for ReLU, a `Constant` for identity.
    less: NodeId,
    select: NodeId,
    x: ValueId,
    identity: bool,
}

fn is_bool_scalar(graph: &Graph, id: ValueId) -> bool {
    let value = &graph.values[id.0];
    value.tensor.dtype == DType::Bool
        && value.tensor.shape.is_empty()
        && matches!(&value.data, Some(TensorData::Bool(v)) if v.len() == 1)
}

fn is_zero(graph: &Graph, id: ValueId) -> bool {
    let value = &graph.values[id.0];
    value.tensor.dtype == DType::Float32
        && value.tensor.shape.is_empty()
        && matches!(&value.data, Some(TensorData::Float32(v)) if v.len() == 1 && v[0].to_bits() == 0)
}

/// Every pattern of `graph`. Shapes are compared only for concrete graphs;
/// runtime models check them when a shape is bound.
fn find(graph: &Graph, concrete: bool) -> Result<Vec<Match>, BackendError> {
    let mut uses = vec![0usize; graph.values.len()];
    for node in &graph.nodes {
        for input in &node.inputs {
            uses[input.0] += 1;
        }
    }
    for output in &graph.outputs {
        uses[output.0] += 1;
    }
    let mut found = Vec::new();
    for node in &graph.nodes {
        if node.operation != Operation::Where {
            continue;
        }
        let [condition, zero, x] = node.inputs[..] else {
            continue;
        };
        let Some(less) = graph.values[condition.0].producer else {
            continue;
        };
        let less_node = &graph.nodes[less.0];
        if zero == x
            && less_node.operation == Operation::Constant
            && is_bool_scalar(graph, condition)
            && uses[condition.0] == 1
        {
            found.push(Match {
                less,
                select: node.id,
                x,
                identity: true,
            });
            continue;
        }
        let same_shape = |a: ValueId, b: ValueId| {
            !concrete || graph.values[a.0].tensor.shape == graph.values[b.0].tensor.shape
        };
        if less_node.operation == Operation::Less
            && less_node.inputs.len() == 2
            && less_node.inputs[0] == x
            && is_zero(graph, less_node.inputs[1])
            && is_zero(graph, zero)
            && uses[condition.0] == 1
            && graph.values[x.0].tensor.dtype == DType::Float32
            && same_shape(condition, x)
            && same_shape(node.outputs[0], x)
        {
            found.push(Match {
                less,
                select: node.id,
                x,
                identity: false,
            });
        }
    }
    for node in &graph.nodes {
        let matched = found
            .iter()
            .any(|m| m.less == node.id || m.select == node.id);
        if matches!(node.operation, Operation::Less | Operation::Where) && !matched {
            return Err(error(FORM));
        }
    }
    for value in &graph.values {
        let condition = found
            .iter()
            .any(|m| graph.nodes[m.less.0].outputs[0] == value.id);
        if value.tensor.dtype == DType::Bool && !condition {
            return Err(error(format!(
                "bool value {} is supported only as the condition of the NaN-preserving ReLU",
                value.id.0
            )));
        }
    }
    Ok(found)
}

/// Check a runtime model's graph for the form, without shapes.
pub fn check_runtime(graph: &Graph) -> Result<(), BackendError> {
    find(graph, false).map(|_| ())
}

/// Replace each pattern by one marked `ReLU`; other `Less`, `Where` and
/// `bool` values are rejected.
// links: DES-CUBECL-008
// satisfies: REQ-CUBECL-018
pub fn rewrite(graph: &Graph) -> Result<Cow<'_, Graph>, BackendError> {
    let found = find(graph, true)?;
    if found.is_empty() {
        return Ok(Cow::Borrowed(graph));
    }
    let removed_node: Vec<bool> = (0..graph.nodes.len())
        .map(|i| found.iter().any(|m| m.less.0 == i))
        .collect();
    let removed_value: Vec<bool> = graph
        .values
        .iter()
        .map(|v| v.producer.is_some_and(|p| removed_node[p.0]))
        .collect();
    let mut value_map = vec![None; graph.values.len()];
    let mut next = 0;
    for (i, removed) in removed_value.iter().enumerate() {
        if !removed {
            value_map[i] = Some(ValueId(next));
            next += 1;
        }
    }
    let mut node_map = vec![None; graph.nodes.len()];
    let mut next = 0;
    for (i, removed) in removed_node.iter().enumerate() {
        if !removed {
            node_map[i] = Some(NodeId(next));
            next += 1;
        }
    }
    let value = |id: ValueId| value_map[id.0].expect("kept value");
    let mut result = graph.clone();
    result.values = graph
        .values
        .iter()
        .filter(|v| value_map[v.id.0].is_some())
        .map(|v| {
            let mut v = v.clone();
            v.id = value(v.id);
            v.producer = v.producer.map(|p| node_map[p.0].expect("kept producer"));
            v
        })
        .collect();
    result.nodes = graph
        .nodes
        .iter()
        .filter(|n| node_map[n.id.0].is_some())
        .map(|n| {
            let mut n = n.clone();
            if let Some(m) = found.iter().find(|m| m.select == n.id) {
                n.inputs = vec![m.x];
                n.attributes.clear();
                if m.identity {
                    let shape = &graph.values[m.x.0].tensor.shape;
                    n.operation = Operation::Reshape;
                    n.attributes.insert(
                        "shape".into(),
                        AttributeValue::Ints(shape.iter().map(|&d| d as i64).collect()),
                    );
                } else {
                    n.operation = Operation::ReLU;
                    n.metadata.insert(MARKER.0.into(), MARKER.1.into());
                }
            }
            n.id = node_map[n.id.0].expect("kept node");
            n.inputs = n.inputs.iter().map(|&i| value(i)).collect();
            n.outputs = n.outputs.iter().map(|&o| value(o)).collect();
            n
        })
        .collect();
    result.inputs = graph.inputs.iter().map(|&i| value(i)).collect();
    result.outputs = graph.outputs.iter().map(|&o| value(o)).collect();
    result.validate().map_err(BackendError::from)?;
    Ok(Cow::Owned(result))
}
