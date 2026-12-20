use super::*;

pub(super) fn validate_reduction(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if input.dtype != output.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    let axes = required_ints(graph, node, "axes")?;
    let axes = normalize_axes(axes, input.shape.len()).ok_or_else(|| {
        ValidationError::InvalidAttribute {
            node,
            name: "axes".to_string(),
        }
    })?;
    let keepdims = optional_bool(graph, node, "keepdims", true)?;
    let expected = reduced_shape(&input.shape, &axes, keepdims);
    if graph.nodes[node.0].operation != Operation::ReduceSum
        && !expected.contains(&0)
        && axes.iter().any(|&axis| input.shape[axis] == 0)
    {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "axes".into(),
        });
    }
    expect_shape(node, expected, &output.shape)
}

/// `ArgMax`: one input, an `int64` output reduced along `axis`.
pub(super) fn validate_argmax(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if output.dtype != DType::Int64 || input.dtype == DType::Bool {
        return Err(ValidationError::DTypeMismatch { node });
    }
    let axis =
        normalize_axis(required_int(graph, node, "axis")?, input.shape.len()).ok_or_else(|| {
            ValidationError::InvalidAttribute {
                node,
                name: "axis".to_string(),
            }
        })?;
    if input.shape[axis] == 0 {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "axis".to_string(),
        });
    }
    let keepdims = optional_bool(graph, node, "keepdims", true)?;
    expect_shape(
        node,
        reduced_shape(&input.shape, &[axis], keepdims),
        &output.shape,
    )
}

fn reduced_shape(shape: &[usize], axes: &[usize], keepdims: bool) -> Vec<usize> {
    if keepdims {
        shape
            .iter()
            .enumerate()
            .map(|(index, dim)| if axes.contains(&index) { 1 } else { *dim })
            .collect()
    } else {
        shape
            .iter()
            .enumerate()
            .filter_map(|(index, dim)| (!axes.contains(&index)).then_some(*dim))
            .collect()
    }
}
