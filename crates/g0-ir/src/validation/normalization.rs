use super::*;

pub(super) fn validate_batch_norm2d(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if input.shape.len() != 4 || input.dtype != output.dtype {
        return Err(ValidationError::ShapeMismatch {
            node,
            expected: input.shape.clone(),
            actual: output.shape.clone(),
        });
    }
    let expected = [input.shape[1]];
    for input_id in &graph.nodes[node.0].inputs[1..] {
        let parameter = graph.tensor(*input_id).expect("validated input");
        if parameter.dtype != input.dtype || parameter.shape != expected {
            return Err(ValidationError::ShapeMismatch {
                node,
                expected: expected.to_vec(),
                actual: parameter.shape.clone(),
            });
        }
    }
    let epsilon = optional_float(graph, node, "epsilon", 1e-5)?;
    if epsilon <= 0.0 {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "epsilon".to_string(),
        });
    }
    expect_shape(node, input.shape.clone(), &output.shape)
}

pub(super) fn validate_norm(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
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
    let normalized_shape = ints_as_shape(
        required_ints(graph, node, "normalized_shape")?,
        node,
        "normalized_shape",
    )?;
    if normalized_shape.is_empty()
        || input.shape.len() < normalized_shape.len()
        || input.shape[input.shape.len() - normalized_shape.len()..] != normalized_shape
    {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "normalized_shape".to_string(),
        });
    }
    let epsilon = optional_float(graph, node, "epsilon", 1e-5)?;
    if epsilon <= 0.0 {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "epsilon".to_string(),
        });
    }
    for parameter_id in &graph.nodes[node.0].inputs[1..] {
        let parameter = graph.tensor(*parameter_id).expect("validated input");
        if parameter.dtype != input.dtype || parameter.shape != normalized_shape {
            return Err(ValidationError::ShapeMismatch {
                node,
                expected: normalized_shape.clone(),
                actual: parameter.shape.clone(),
            });
        }
    }
    expect_shape(node, input.shape.clone(), &output.shape)
}

// links: DES-OPS-004
// satisfies: REQ-OPS-008
// satisfies: REQ-OPS-048
pub(super) fn validate_softmax(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    validate_same_input_output(graph, node)?;
    let rank = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input")
        .shape
        .len();
    let axis = if graph.nodes[node.0].attributes.contains_key("axis") {
        required_int(graph, node, "axis")?
    } else {
        -1
    };
    if normalize_axis(axis, rank).is_none() {
        return Err(ValidationError::InvalidSoftmaxAxis { node, axis, rank });
    }
    Ok(())
}
