use super::*;

/// How the emitted code computes one `MatMul`.
pub(super) enum MatMulPlan {
    /// A batched (or plain) left operand times a shared rank-2 right operand,
    /// computed as one `m×k` by `k×n` product.
    Tall {
        left: ValueId,
        right: ValueId,
        m: usize,
        k: usize,
        n: usize,
    },
    /// Batches where each operand is either per-batch or shared (stride 0).
    Batched {
        left: ValueId,
        right: ValueId,
        batches: usize,
        left_stride: usize,
        right_stride: usize,
        m: usize,
        k: usize,
        n: usize,
    },
    /// Any other batch broadcast, through the shared kernel.
    General { left: ValueId, right: ValueId },
}

pub(super) fn matmul_plan(
    graph: &Graph,
    node: &Node,
    broadcast_operands: &[Option<ValueId>],
) -> MatMulPlan {
    // MatMul broadcasts batch dimensions itself, so an `Expand` feeding it is
    // skipped and its input is read directly.
    let operand = |value: ValueId| broadcast_operands[value.0].unwrap_or(value);
    let (left, right) = (operand(node.inputs[0]), operand(node.inputs[1]));
    if !is_float(graph, node.outputs[0]) {
        // The tuned matmul helpers are f32-only; float64 uses the kernel.
        return MatMulPlan::General { left, right };
    }
    let left_shape = &graph.values[left.0].tensor.shape;
    let right_shape = &graph.values[right.0].tensor.shape;
    let output_shape = &graph.values[node.outputs[0].0].tensor.shape;
    let (m, k) = (
        left_shape[left_shape.len() - 2],
        left_shape[left_shape.len() - 1],
    );
    let n = right_shape[right_shape.len() - 1];
    let batches = element_count(&output_shape[..output_shape.len() - 2]);
    let left_batches = element_count(&left_shape[..left_shape.len() - 2]);
    let right_batches = element_count(&right_shape[..right_shape.len() - 2]);

    if right_shape.len() == 2 && left_batches == batches {
        return MatMulPlan::Tall {
            left,
            right,
            m: batches * m,
            k,
            n,
        };
    }
    // Broadcastable batch shapes with equal element counts are equal up to
    // size-one dimensions, so the batches share one row-major order.
    let stride = |count: usize, size: usize| match count {
        _ if count == batches => Some(size),
        1 => Some(0),
        _ => None,
    };
    match (stride(left_batches, m * k), stride(right_batches, k * n)) {
        (Some(left_stride), Some(right_stride)) => MatMulPlan::Batched {
            left,
            right,
            batches,
            left_stride,
            right_stride,
            m,
            k,
            n,
        },
        _ => MatMulPlan::General { left, right },
    }
}

/// For each `Expand` output that only feeds `MatMul` operands and leaves the
/// matrix dimensions unchanged, the expanded input. MatMul broadcasts batch
/// dimensions, so such an `Expand` needs no copy.
pub(super) fn matmul_broadcast_operands(graph: &Graph) -> Vec<Option<ValueId>> {
    let mut only_matmul = vec![true; graph.values.len()];
    for node in &graph.nodes {
        if node.operation != Operation::MatMul {
            for input in &node.inputs {
                only_matmul[input.0] = false;
            }
        }
    }
    for output in &graph.outputs {
        only_matmul[output.0] = false;
    }
    let mut operands = vec![None; graph.values.len()];
    for node in &graph.nodes {
        if node.operation != Operation::Expand || !is_float(graph, node.outputs[0]) {
            continue;
        }
        let (input, output) = (node.inputs[0], node.outputs[0]);
        let input_shape = &graph.values[input.0].tensor.shape;
        let output_shape = &graph.values[output.0].tensor.shape;
        let keeps_matrix = input_shape.len() >= 2
            && input_shape[input_shape.len() - 2..] == output_shape[output_shape.len() - 2..];
        if keeps_matrix && only_matmul[output.0] {
            operands[output.0] = Some(input);
        }
    }
    operands
}

/// Only change the physical layout of a private right operand. Any other
/// consumer (including returning the weight) requires the canonical layout.
// links: DES-RUST-003
// satisfies: REQ-RUST-005
pub(super) fn packed_matrices(graph: &Graph, lifetimes: &[crate::TensorLifetime]) -> Vec<bool> {
    let mut packed = vec![false; graph.values.len()];
    for node in &graph.nodes {
        if node.operation != Operation::MatMul {
            continue;
        }
        let right = node.inputs[1];
        let value = &graph.values[right.0];
        let [k, n] = value.tensor.shape.as_slice() else {
            continue;
        };
        if *k >= 64
            && *n >= 64
            && n % 32 == 0
            && element_count(&graph.values[node.inputs[0].0].tensor.shape) == *k
            && lifetimes[right.0].uses == 1
            && lifetimes[right.0].last < graph.nodes.len()
            && matches!(value.data, Some(TensorData::Float32(_)))
        {
            packed[right.0] = true;
        }
    }
    packed
}
