use super::*;

// links: DES-EXE-003
// satisfies: REQ-EXE-006
// satisfies: REQ-EXE-007
pub(super) fn validate_reference_profile(
    graph: &Graph,
    allow_external: bool,
) -> Result<(), ExecutorError> {
    if graph.outputs.is_empty() {
        return Err(ExecutorError::RequiresSingleOutput);
    }

    for value in &graph.values {
        match &value.tensor.quantization {
            None => {}
            Some(crate::types::Quantization::Linear(_))
                if value.producer.is_some_and(|producer| {
                    graph.nodes[producer.0].operation == Operation::Constant
                }) => {}
            Some(_) => return Err(ExecutorError::UnsupportedQuantization { value: value.id }),
        }
        if !matches!(
            value.tensor.dtype,
            DType::Float32
                | DType::Float64
                | DType::BFloat16
                | DType::Float16
                | DType::Int32
                | DType::Int64
                | DType::Bool
        ) {
            return Err(ExecutorError::UnsupportedDType {
                value: value.id,
                dtype: value.tensor.dtype.clone(),
            });
        }
    }

    for node in &graph.nodes {
        let integer_arithmetic = node.operation.integer_arithmetic();
        if !node.operation.accepts_any_element() {
            for value in node.inputs.iter().chain(&node.outputs) {
                let dtype = &graph.values[value.0].tensor.dtype;
                let index_output = node.operation == Operation::ArgMax
                    && node.outputs.contains(value)
                    && *dtype == DType::Int64;
                let allowed = matches!(
                    dtype,
                    DType::Float32 | DType::Float64 | DType::BFloat16 | DType::Float16
                ) || integer_arithmetic
                    && matches!(dtype, DType::Int32 | DType::Int64)
                    || index_output;
                if !allowed {
                    return Err(ExecutorError::UnsupportedDType {
                        value: *value,
                        dtype: dtype.clone(),
                    });
                }
            }
        }

        if node.operation == Operation::Constant {
            let value_id = node.outputs[0];
            match graph.values[value_id.0].data.as_ref() {
                Some(
                    TensorData::Float32(_)
                    | TensorData::Float64(_)
                    | TensorData::Int64(_)
                    | TensorData::Bool(_),
                ) => {}
                Some(TensorData::External(reference)) if allow_external => {
                    let valid_storage = matches!(
                        reference.storage_dtype,
                        WeightStorageDType::Float32
                            | WeightStorageDType::Float64
                            | WeightStorageDType::BFloat16
                            | WeightStorageDType::Float16
                    ) || (reference.storage_dtype.is_integer()
                        && matches!(
                            graph.values[value_id.0].tensor.quantization,
                            Some(crate::types::Quantization::Linear(_))
                        ));
                    if !valid_storage {
                        return Err(ExecutorError::InvalidExternalData {
                            value: value_id,
                            message:
                                "reference executor requires float or linearly quantized storage"
                                    .to_string(),
                        });
                    }
                }
                Some(TensorData::External(_)) => {
                    return Err(ExecutorError::ExternalResolverRequired { value: value_id })
                }
                None => return Err(ExecutorError::MissingConstantData { value: value_id }),
            }
        }
    }

    Ok(())
}
