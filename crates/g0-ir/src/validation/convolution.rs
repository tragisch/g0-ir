use super::*;
use crate::graph::convolution_output_dim;

// links: DES-OPS-007
// satisfies: REQ-OPS-060
pub(super) fn validate_conv2d(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    let input_count = graph.nodes[node.0].inputs.len();
    expect_outputs(graph, node, 1)?;
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let weights = graph
        .tensor(graph.nodes[node.0].inputs[1])
        .expect("validated input");
    if input.shape.len() != 4 || weights.shape.len() != 4 || input.dtype != weights.dtype {
        return Err(ValidationError::InvalidMatMul {
            node,
            left: input.shape.clone(),
            right: weights.shape.clone(),
        });
    }
    let strides = ints_as_fixed_array(graph, node, "strides", [1, 1])?;
    let pads = ints_as_fixed_array(graph, node, "pads", [0, 0, 0, 0])?;
    let dilations = ints_as_fixed_array(graph, node, "dilations", [1, 1])?;
    let groups = optional_int(graph, node, "groups", 1)?;
    if strides.contains(&0)
        || dilations.contains(&0)
        || groups == 0
        || input.shape[1] % groups != 0
        || weights.shape[1] != input.shape[1] / groups
    {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "strides/dilations/groups".to_string(),
        });
    }
    if weights.shape[0] % groups != 0 {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "groups (output channels must be divisible by groups)".into(),
        });
    }
    if input_count == 3 {
        let bias = graph
            .tensor(graph.nodes[node.0].inputs[2])
            .expect("validated input");
        if bias.dtype != input.dtype || bias.shape != [weights.shape[0]] {
            return Err(ValidationError::ShapeMismatch {
                node,
                expected: vec![weights.shape[0]],
                actual: bias.shape.clone(),
            });
        }
    }
    let height = convolution_output_dim(
        input.shape[2],
        weights.shape[2],
        pads[0],
        pads[2],
        strides[0],
        dilations[0],
    )
    .ok_or_else(|| ValidationError::InvalidAttribute {
        node,
        name: "pads/strides/dilations".to_string(),
    })?;
    let width = convolution_output_dim(
        input.shape[3],
        weights.shape[3],
        pads[1],
        pads[3],
        strides[1],
        dilations[1],
    )
    .ok_or_else(|| ValidationError::InvalidAttribute {
        node,
        name: "pads/strides/dilations".to_string(),
    })?;
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if output.dtype != input.dtype {
        return Err(ValidationError::DTypeMismatch { node });
    }
    expect_shape(
        node,
        vec![input.shape[0], weights.shape[0], height, width],
        &output.shape,
    )
}

// links: DES-OPS-007
// satisfies: REQ-OPS-031
// satisfies: REQ-OPS-032
pub(super) fn validate_pool2d(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;
    if graph.nodes[node.0].operation == Operation::AveragePool2D {
        optional_bool(graph, node, "count_include_pad", false)?;
    }
    let input = graph
        .tensor(graph.nodes[node.0].inputs[0])
        .expect("validated input");
    let output = graph
        .tensor(graph.nodes[node.0].outputs[0])
        .expect("validated output");
    if input.shape.len() != 4 || input.dtype != output.dtype {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "input".to_string(),
        });
    }
    let kernel = ints_as_fixed_array(graph, node, "kernel", [0, 0])?;
    let strides = ints_as_fixed_array(graph, node, "strides", kernel)?;
    let pads = ints_as_fixed_array(graph, node, "pads", [0, 0, 0, 0])?;
    if kernel.contains(&0) || strides.contains(&0) {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: "kernel/strides".to_string(),
        });
    }
    let height = convolution_output_dim(input.shape[2], kernel[0], pads[0], pads[2], strides[0], 1)
        .ok_or_else(|| ValidationError::InvalidAttribute {
            node,
            name: "kernel/pads/strides".to_string(),
        })?;
    let width = convolution_output_dim(input.shape[3], kernel[1], pads[1], pads[3], strides[1], 1)
        .ok_or_else(|| ValidationError::InvalidAttribute {
            node,
            name: "kernel/pads/strides".to_string(),
        })?;
    expect_shape(
        node,
        vec![input.shape[0], input.shape[1], height, width],
        &output.shape,
    )
}
