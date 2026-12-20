use super::*;

/// Checks `graph.state`: each pair names an existing graph input and graph
/// output of the same dtype and shape, has a depth of at least 1, and no
/// input or output is in two pairs.
// links: DES-STA-001
// satisfies: REQ-STA-001
// satisfies: REQ-STA-004
pub(super) fn validate_state(graph: &Graph) -> Result<(), ValidationError> {
    let invalid = |pair: usize, reason: String| ValidationError::InvalidState { pair, reason };
    for (index, pair) in graph.state.iter().enumerate() {
        if pair.depth == 0 {
            return Err(invalid(index, "depth must be at least 1".to_string()));
        }
        let input = graph.inputs.get(pair.input).ok_or_else(|| {
            invalid(
                index,
                format!("input position {} is outside the graph inputs", pair.input),
            )
        })?;
        let output = graph.outputs.get(pair.output).ok_or_else(|| {
            invalid(
                index,
                format!(
                    "output position {} is outside the graph outputs",
                    pair.output
                ),
            )
        })?;
        if graph.state[..index]
            .iter()
            .any(|other| other.input == pair.input)
        {
            return Err(invalid(
                index,
                format!("input position {} is already a state input", pair.input),
            ));
        }
        if graph.state[..index]
            .iter()
            .any(|other| other.output == pair.output)
        {
            return Err(invalid(
                index,
                format!("output position {} is already a state output", pair.output),
            ));
        }
        let (Some(input_value), Some(output_value)) =
            (graph.values.get(input.0), graph.values.get(output.0))
        else {
            continue;
        };
        if input_value.tensor.dtype != output_value.tensor.dtype
            || input_value.tensor.shape != output_value.tensor.shape
        {
            return Err(invalid(
                index,
                format!(
                    "input v{} ({} {:?}) and output v{} ({} {:?}) differ in dtype or shape",
                    input.0,
                    input_value.tensor.dtype.as_str(),
                    input_value.tensor.shape,
                    output.0,
                    output_value.tensor.dtype.as_str(),
                    output_value.tensor.shape
                ),
            ));
        }
    }
    Ok(())
}
