use super::*;

pub(super) fn validate_matmul(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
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
    if left.shape.len() < 2
        || right.shape.len() < 2
        || graph.opset_version == 1 && (left.shape.len() > 2 || right.shape.len() > 2)
        || left.shape[left.shape.len() - 1] != right.shape[right.shape.len() - 2]
        || broadcast_shape(
            &left.shape[..left.shape.len() - 2],
            &right.shape[..right.shape.len() - 2],
        )
        .is_none()
    {
        return Err(ValidationError::InvalidMatMul {
            node,
            left: left.shape.clone(),
            right: right.shape.clone(),
        });
    }

    let mut expected = broadcast_shape(
        &left.shape[..left.shape.len() - 2],
        &right.shape[..right.shape.len() - 2],
    )
    .expect("checked MatMul batch broadcast");
    expected.extend([
        left.shape[left.shape.len() - 2],
        right.shape[right.shape.len() - 1],
    ]);
    expect_shape(node, expected, &output.shape)
}
