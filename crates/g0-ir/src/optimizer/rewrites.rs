use super::*;

/// For a `Transpose` whose (already optimized) input is itself a
/// `Transpose`, the outer source and the composed permutation. Applying
/// `inner` and then `outer` reads output axis `i` from source axis
/// `inner[outer[i]]`.
// links: DES-OPT-002
// satisfies: REQ-OPT-004
pub(super) fn merged_transpose(
    optimized: &Graph,
    node: &Node,
    mapped_inputs: &[ValueId],
) -> Option<(ValueId, Vec<i64>)> {
    if node.operation != Operation::Transpose {
        return None;
    }
    let input = *mapped_inputs.first()?;
    let producer = &optimized.nodes[optimized.values[input.0].producer?.0];
    if producer.operation != Operation::Transpose {
        return None;
    }
    let perm = |node: &Node| match node.attributes.get("perm") {
        Some(AttributeValue::Ints(perm)) => Some(perm.clone()),
        _ => None,
    };
    let (inner, outer) = (perm(producer)?, perm(node)?);
    let composed = outer
        .iter()
        .map(|axis| inner.get(usize::try_from(*axis).ok()?).copied())
        .collect::<Option<Vec<_>>>()?;
    Some((producer.inputs[0], composed))
}

/// For a value produced by a reshape-like operation, that operation's input:
/// a `Reshape` of it can read the input directly.
// links: DES-OPT-002
// satisfies: REQ-OPT-004
pub(super) fn reshape_source(optimized: &Graph, value: ValueId) -> Option<ValueId> {
    let producer = &optimized.nodes[optimized.values[value.0].producer?.0];
    matches!(
        producer.operation,
        Operation::Reshape | Operation::Squeeze | Operation::Unsqueeze
    )
    .then(|| producer.inputs[0])
}

/// `MatMul` broadcasts batch dimensions itself, so an `Expand` of an operand
/// that leaves the matrix dimensions alone is redundant: the matmul reads the
/// expanded tensor's input when that still yields the same output shape.
// links: DES-OPT-002
// satisfies: REQ-OPT-005
pub(super) fn expanded_matmul_operands(
    graph: &Graph,
    node: &Node,
    optimized: &Graph,
    inputs: &mut [ValueId],
) {
    let output_shape = &graph.values[node.outputs[0].0].tensor.shape;
    for index in 0..2 {
        let Some(expand) = producer_of(optimized, inputs[index], Operation::Expand) else {
            continue;
        };
        let source = expand.inputs[0];
        let source_shape = &optimized.values[source.0].tensor.shape;
        let expanded_shape = &optimized.values[inputs[index].0].tensor.shape;
        let matrix = |shape: &[usize]| shape[shape.len().saturating_sub(2)..].to_vec();
        if source_shape.len() < 2 || matrix(source_shape) != matrix(expanded_shape) {
            continue;
        }
        let batch = |shape: &[usize]| shape[..shape.len() - 2].to_vec();
        let other = &optimized.values[inputs[1 - index].0].tensor.shape;
        if crate::graph::broadcast_shape(&batch(other), &batch(source_shape)).as_deref()
            == Some(&output_shape[..output_shape.len() - 2])
        {
            inputs[index] = source;
        }
    }
}

fn producer_of(graph: &Graph, value: ValueId, operation: Operation) -> Option<&Node> {
    let node = &graph.nodes[graph.values[value.0].producer?.0];
    (node.operation == operation).then_some(node)
}

fn softmax_axis(graph: &Graph, node: &Node) -> Option<usize> {
    let rank = graph.values[node.inputs[0].0].tensor.shape.len();
    match node.attributes.get("axis") {
        None => rank.checked_sub(1),
        Some(AttributeValue::Int(axis)) => {
            let axis = if *axis < 0 { rank as i64 + axis } else { *axis };
            usize::try_from(axis).ok().filter(|axis| *axis < rank)
        }
        Some(_) => None,
    }
}

fn cast_target(node: &Node) -> Option<&str> {
    match node.attributes.get("to") {
        Some(AttributeValue::String(to)) => Some(to),
        _ => None,
    }
}

fn float_constant(graph: &Graph, value: ValueId) -> Option<&[f32]> {
    match graph.values[value.0].data.as_ref()? {
        TensorData::Float32(data) => Some(data),
        _ => None,
    }
}

/// Matches the attention padding mask PyTorch exports around `Softmax`:
///
/// `Where(Not(Cast(bool, ReduceMax(Cast(float32, Not(Equal(x, c)))))), 0, Softmax(x))`
///
/// A lane whose elements all equal `c` yields zeros. Returns `x`, the
/// softmax axis, and `c`.
// links: DES-OPT-003
// satisfies: REQ-OPT-008
pub(super) fn masked_softmax_pattern(
    optimized: &Graph,
    inputs: &[ValueId],
) -> Option<(ValueId, i64, f64)> {
    let [condition, zeros, softmax] = inputs[..] else {
        return None;
    };
    if !float_constant(optimized, zeros)?
        .iter()
        .all(|value| *value == 0.0)
    {
        return None;
    }
    let softmax = producer_of(optimized, softmax, Operation::Softmax)?;
    let scores = softmax.inputs[0];
    let axis = softmax_axis(optimized, softmax)?;

    let not = producer_of(optimized, condition, Operation::Not)?;
    let to_bool = producer_of(optimized, not.inputs[0], Operation::Cast)?;
    (cast_target(to_bool)? == "bool").then_some(())?;
    let reduce = producer_of(optimized, to_bool.inputs[0], Operation::ReduceMax)?;
    let reduced_axes = match reduce.attributes.get("axes") {
        Some(AttributeValue::Ints(axes)) => axes.clone(),
        _ => return None,
    };
    let rank = optimized.values[scores.0].tensor.shape.len() as i64;
    let normalized = |axis: i64| if axis < 0 { axis + rank } else { axis };
    if reduced_axes.len() != 1
        || normalized(reduced_axes[0]) != axis as i64
        || reduce.attributes.get("keepdims") != Some(&AttributeValue::Bool(true))
    {
        return None;
    }
    let to_float = producer_of(optimized, reduce.inputs[0], Operation::Cast)?;
    (cast_target(to_float)? == "float32").then_some(())?;
    let not_equal = producer_of(optimized, to_float.inputs[0], Operation::Not)?;
    let equal = producer_of(optimized, not_equal.inputs[0], Operation::Equal)?;
    let (left, right) = (equal.inputs[0], equal.inputs[1]);
    let mask = match (
        float_constant(optimized, left),
        float_constant(optimized, right),
    ) {
        (None, Some(value)) if left == scores => value,
        (Some(value), None) if right == scores => value,
        _ => return None,
    };
    let [mask] = mask[..] else {
        return None;
    };
    mask.is_finite()
        .then_some((scores, axis as i64, f64::from(mask)))
}

// links: DES-OPT-002
// satisfies: REQ-OPT-004
pub(super) fn is_identity_node(graph: &Graph, node: &Node) -> bool {
    let input = node.inputs.first().copied();
    let output = node.outputs.first().copied();
    let (Some(input), Some(output)) = (input, output) else {
        return false;
    };
    let input_tensor = &graph.values[input.0].tensor;
    let output_tensor = &graph.values[output.0].tensor;
    if input_tensor.dtype != output_tensor.dtype
        || input_tensor.shape != output_tensor.shape
        || input_tensor.layout != output_tensor.layout
        || input_tensor.quantization != output_tensor.quantization
    {
        return false;
    }

    match node.operation {
        Operation::Reshape | Operation::Expand => true,
        Operation::Transpose => matches!(
            node.attributes.get("perm"),
            Some(AttributeValue::Ints(perm))
                if perm.iter().enumerate().all(|(index, value)| *value == index as i64)
        ),
        _ => false,
    }
}
