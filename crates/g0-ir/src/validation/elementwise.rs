use super::*;

pub(super) fn validate_add(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    validate_binary_elementwise(graph, node)
}

pub(super) fn validate_binary_elementwise(
    graph: &Graph,
    node: NodeId,
) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;

    let left = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let right = graph
        .tensor(graph.nodes[node.0].inputs[1])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");

    if left.dtype != right.dtype || left.dtype != output.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }

    let expected = broadcast_shape(&left.shape, &right.shape).ok_or_else(|| {
        ValidationError::InvalidBroadcast {
            node,
            left: left.shape.clone(),
            right: right.shape.clone(),
        }
    })?;
    expect_shape(node, expected, &output.shape)
}

/// `Clip`: same shape and dtype; optional `min`/`max` bounds that are not
/// NaN and satisfy `min <= max`.
pub(super) fn validate_clip(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    validate_same_input_output(graph, node)?;
    let bound = |name: &str| -> Result<Option<f64>, ValidationError> {
        match graph.nodes[node.0].attributes.get(name) {
            None => Ok(None),
            Some(AttributeValue::Float(value)) if !value.is_nan() => Ok(Some(*value)),
            Some(AttributeValue::Int(value)) => Ok(Some(*value as f64)),
            Some(_) => Err(ValidationError::InvalidAttribute {
                node,
                name: name.to_string(),
            }),
        }
    };
    if let (Some(low), Some(high)) = (bound("min")?, bound("max")?) {
        if low > high {
            return Err(ValidationError::InvalidAttribute {
                node,
                name: "min".to_string(),
            });
        }
    }
    Ok(())
}

pub(super) fn validate_where(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let condition = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let on_true = graph
        .tensor(graph.nodes[node.0].inputs[1])
        .expect("validated input");
    let on_false = graph
        .tensor(graph.nodes[node.0].inputs[2])
        .expect("validated input");
    if condition.dtype != DType::Bool || on_true.dtype != on_false.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    let expected = broadcast_shape(&condition.shape, &on_true.shape)
        .and_then(|shape| broadcast_shape(&shape, &on_false.shape))
        .ok_or_else(|| ValidationError::InvalidBroadcast {
            node,
            left: on_true.shape.clone(),
            right: on_false.shape.clone(),
        })?;
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if output.dtype != on_true.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_boolean_binary(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let left = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let right = graph
        .tensor(graph.nodes[node.0].inputs[1])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    let logical = matches!(
        graph.nodes[node.0].operation,
        Operation::And | Operation::Or
    );
    if left.dtype != right.dtype
        || output.dtype != DType::Bool
        || logical && left.dtype != DType::Bool
    {
        return Err(ValidationError::DTypeMismatch { node });
    }
    let expected = broadcast_shape(&left.shape, &right.shape).ok_or_else(|| {
        ValidationError::InvalidBroadcast {
            node,
            left: left.shape.clone(),
            right: right.shape.clone(),
        }
    })?;
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_not(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    validate_same_input_output(graph, node)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    if input.dtype != DType::Bool {
        return Err(ValidationError::DTypeMismatch { node });
    }
    Ok(())
}

pub(super) fn validate_cast(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    let target = match graph.nodes[node.0].attributes.get("to") {
        Some(AttributeValue::String(name)) => DType::from_str(name),
        Some(_) => None,
        None => {
            return Err(ValidationError::MissingAttribute {
                node,
                name: "to".to_string(),
            })
        }
    };
    if target.as_ref() != Some(&output.dtype) {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "to".to_string(),
        });
    }
    expect_shape(node, input.shape.clone(), &output.shape)
}

pub(super) fn validate_range(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let number = |name: &str| match graph.nodes[node.0].attributes.get(name) {
        Some(AttributeValue::Int(value)) => Ok(*value as f64),
        Some(AttributeValue::Float(value)) if value.is_finite() => Ok(*value),
        Some(_) => Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        }),
        None => Err(ValidationError::MissingAttribute {
            node,
            name: name.to_string(),
        }),
    };
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if !matches!(
        output.dtype,
        DType::Float32 | DType::Float64 | DType::Int32 | DType::Int64
    ) {
        return Err(ValidationError::DTypeMismatch { node });
    }
    let length = if matches!(output.dtype, DType::Int32 | DType::Int64) {
        let integer = |name: &str| {
            let attribute = graph.nodes[node.0].attributes.get(name).ok_or_else(|| {
                ValidationError::MissingAttribute {
                    node,
                    name: name.into(),
                }
            })?;
            crate::graph::range_integer(attribute).ok_or_else(|| {
                ValidationError::InvalidAttribute {
                    node,
                    name: name.into(),
                }
            })
        };
        crate::graph::range_length_i64(integer("start")?, integer("limit")?, integer("delta")?)
    } else {
        crate::graph::range_length(number("start")?, number("limit")?, number("delta")?)
    }
    .ok_or_else(|| ValidationError::InvalidAttribute {
        node,
        name: "delta".into(),
    })?;
    expect_shape(node, vec![length], &output.shape)
}

pub(super) fn validate_same_input_output(
    graph: &Graph,
    node: NodeId,
) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;

    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if !input.same_shape_and_dtype(output) {
        return Err(ValidationError::ShapeMismatch {
            node,
            expected: input.shape.clone(),
            actual: output.shape.clone(),
        });
    }
    Ok(())
}
