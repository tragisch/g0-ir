use super::*;
use crate::graph::slice_length;

pub(super) fn validate_concat(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    let inputs = &graph.nodes[node.0].inputs;
    expect_outputs(graph, node, 1)?;
    let first = graph.tensor(inputs[0]).expect("validated input");
    let axis =
        normalize_axis(required_int(graph, node, "axis")?, first.shape.len()).ok_or_else(|| {
            ValidationError::InvalidAttribute {
                node,
                name: "axis".to_string(),
            }
        })?;
    let mut expected = first.shape.clone();
    for input_id in &inputs[1..] {
        let input = graph.tensor(*input_id).expect("validated input");
        if input.dtype != first.dtype {
            return Err(ValidationError::DTypeMismatch { node });
        }
        if input.shape.len() != first.shape.len()
            || input
                .shape
                .iter()
                .enumerate()
                .any(|(index, dim)| index != axis && *dim != first.shape[index])
        {
            return Err(ValidationError::ShapeMismatch {
                node,
                expected: first.shape.clone(),
                actual: input.shape.clone(),
            });
        }
        expected[axis] = expected[axis]
            .checked_add(input.shape[axis])
            .ok_or_else(|| ValidationError::InvalidAttribute {
                node,
                name: "axis".into(),
            })?;
    }
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if output.dtype != first.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_gather(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let data = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let indices = graph
        .tensor(graph.nodes[node.0].inputs[1])
        .expect("validated input");
    if !matches!(indices.dtype, DType::Int32 | DType::Int64) {
        return Err(ValidationError::DTypeMismatch { node });
    }
    let axis =
        normalize_axis(required_int(graph, node, "axis")?, data.shape.len()).ok_or_else(|| {
            ValidationError::InvalidAttribute {
                node,
                name: "axis".to_string(),
            }
        })?;
    let mut expected = data.shape[..axis].to_vec();
    expected.extend(&indices.shape);
    expected.extend(&data.shape[axis + 1..]);
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if output.dtype != data.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_slice(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let starts = required_ints(graph, node, "starts")?;
    let ends = required_ints(graph, node, "ends")?;
    let axes = optional_ints(graph, node, "axes")?
        .unwrap_or_else(|| (0..starts.len()).map(|axis| axis as i64).collect());
    let steps = optional_ints(graph, node, "steps")?.unwrap_or_else(|| vec![1; starts.len()]);
    if starts.is_empty()
        || starts.len() != ends.len()
        || starts.len() != axes.len()
        || starts.len() != steps.len()
    {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "starts/ends/axes/steps".to_string(),
        });
    }
    let mut expected = input.shape.clone();
    let mut seen = Vec::new();
    for ((start, end), (axis, step)) in starts.iter().zip(ends).zip(axes.iter().zip(steps)) {
        let axis = normalize_axis(*axis, input.shape.len()).ok_or_else(|| {
            ValidationError::InvalidAttribute {
                node,
                name: "axes".to_string(),
            }
        })?;
        if step == 0 || seen.contains(&axis) {
            return Err(ValidationError::InvalidAttribute {
                node,
                name: "steps/axes".to_string(),
            });
        }
        expected[axis] = slice_length(input.shape[axis], *start, *end, step);
        seen.push(axis);
    }
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if output.dtype != input.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_expand(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    let shape = ints_as_shape(required_ints(graph, node, "shape")?, node, "shape")?;
    if input.dtype != output.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    if broadcast_shape(&input.shape, &shape) != Some(shape.clone()) {
        return Err(ValidationError::InvalidBroadcast {
            node,
            left: input.shape.clone(),
            right: shape,
        });
    }
    expect_shape(node, shape, &output.shape)
}

pub(super) fn validate_squeeze(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    let axes = required_ints(graph, node, "axes")?;
    let axes = normalize_axes(axes, input.shape.len()).ok_or_else(|| {
        ValidationError::InvalidAttribute {
            node,
            name: "axes".to_string(),
        }
    })?;
    if axes.iter().any(|axis| input.shape[*axis] != 1) {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "axes".to_string(),
        });
    }
    let expected = input
        .shape
        .iter()
        .enumerate()
        .filter_map(|(index, dim)| (!axes.contains(&index)).then_some(*dim))
        .collect::<Vec<_>>();
    if input.dtype != output.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_unsqueeze(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    let axes = required_ints(graph, node, "axes")?;
    let output_rank = input.shape.len() + axes.len();
    let axes =
        normalize_axes(axes, output_rank).ok_or_else(|| ValidationError::InvalidAttribute {
            node,
            name: "axes".to_string(),
        })?;
    let mut expected = Vec::with_capacity(output_rank);
    let mut input_index = 0;
    for index in 0..output_rank {
        if axes.contains(&index) {
            expected.push(1);
        } else {
            expected.push(input.shape[input_index]);
            input_index += 1;
        }
    }
    if input.dtype != output.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_pad(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    let pads = ints_as_shape(required_ints(graph, node, "pads")?, node, "pads")?;
    if pads.len() != input.shape.len() * 2 || input.dtype != output.dtype {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "pads".to_string(),
        });
    }
    if let Some(mode) = graph.nodes[node.0].attributes.get("mode") {
        if !matches!(mode, AttributeValue::String(value) if value == "constant") {
            return Err(ValidationError::InvalidAttribute {
                node,
                name: "mode".to_string(),
            });
        }
    }
    if let Some(value) = graph.nodes[node.0].attributes.get("value") {
        match value {
            AttributeValue::Float(value) if value.is_finite() => {}
            AttributeValue::Int(_) => {}
            _ => {
                return Err(ValidationError::InvalidAttribute {
                    node,
                    name: "value".to_string(),
                })
            }
        }
    }
    let rank = input.shape.len();
    let expected = input
        .shape
        .iter()
        .enumerate()
        .map(|(index, dim)| {
            dim.checked_add(pads[index])?
                .checked_add(pads[index + rank])
        })
        .collect::<Option<Vec<_>>>()
        .ok_or_else(|| ValidationError::InvalidAttribute {
            node,
            name: "pads".into(),
        })?;
    expect_shape(node, expected, &output.shape)
}

pub(super) fn validate_reshape(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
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

    let Some(AttributeValue::Ints(shape)) = graph.nodes[node.0].attributes.get("shape") else {
        return Err(ValidationError::MissingAttribute {
            node,
            name: "shape".to_string(),
        });
    };
    let shape = shape
        .iter()
        .map(|dim| {
            usize::try_from(*dim).map_err(|_| ValidationError::InvalidAttribute {
                node,
                name: "shape".to_string(),
            })
        })
        .collect::<Result<Vec<_>, _>>()?;

    if shape != output.shape {
        return Err(ValidationError::ShapeMismatch {
            node,
            expected: shape,
            actual: output.shape.clone(),
        });
    }
    if element_count(&input.shape) != element_count(&output.shape) {
        return Err(ValidationError::InvalidReshape {
            node,
            from: input.shape.clone(),
            to: output.shape.clone(),
        });
    }

    Ok(())
}

pub(super) fn validate_transpose(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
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

    let Some(AttributeValue::Ints(perm)) = graph.nodes[node.0].attributes.get("perm") else {
        return Err(ValidationError::MissingAttribute {
            node,
            name: "perm".to_string(),
        });
    };

    let rank = input.shape.len();
    if perm.len() != rank {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "perm".to_string(),
        });
    }

    let mut perm_indices = Vec::with_capacity(perm.len());
    let mut seen = vec![false; rank];
    for &p in perm {
        let idx = usize::try_from(p).map_err(|_| ValidationError::InvalidAttribute {
            node,
            name: "perm".to_string(),
        })?;
        if idx >= rank || seen[idx] {
            return Err(ValidationError::InvalidAttribute {
                node,
                name: "perm".to_string(),
            });
        }
        seen[idx] = true;
        perm_indices.push(idx);
    }

    let expected_shape: Vec<usize> = perm_indices.iter().map(|&idx| input.shape[idx]).collect();
    if output.shape != expected_shape {
        return Err(ValidationError::ShapeMismatch {
            node,
            expected: expected_shape,
            actual: output.shape.clone(),
        });
    }

    Ok(())
}
