use super::evaluation::{round_to, runtime_value, unary_function};
use super::*;

impl ReferenceExecutor {
    // links: DES-EXE-001
    // satisfies: REQ-EXE-002
    // satisfies: REQ-EXE-003
    // links: DES-EXE-002
    // satisfies: REQ-EXE-004
    // satisfies: REQ-EXE-005
    pub(super) fn execute_bound(
        &self,
        bindings: Vec<(ValueId, TensorValue)>,
    ) -> Result<Vec<TensorValue>, ExecutorError> {
        self.expect_input_count(bindings.len())?;
        let mut values: Vec<Option<TensorValue>> = vec![None; self.graph.values.len()];
        for (value_id, data) in bindings {
            let value = &self.graph.values[value_id.0];
            let expected = element_count(&value.tensor.shape);
            if data.len() != expected {
                return Err(ExecutorError::InputLengthMismatch {
                    value: value_id,
                    expected,
                    actual: data.len(),
                });
            }
            let matches_dtype = match (&value.tensor.dtype, &data) {
                (DType::Float32 | DType::BFloat16 | DType::Float16, TensorValue::F32(_))
                | (DType::Float64, TensorValue::F64(_))
                | (DType::Bool, TensorValue::Bool(_)) => true,
                (DType::Int64, TensorValue::I64(_)) => true,
                (DType::Int32, TensorValue::I64(values)) => {
                    values.iter().all(|value| i32::try_from(*value).is_ok())
                }
                _ => false,
            };
            if !matches_dtype {
                return Err(ExecutorError::InputDTypeMismatch {
                    value: value_id,
                    expected: value.tensor.dtype.clone(),
                });
            }
            // Bound 16-bit inputs are rounded like every other 16-bit value.
            let data = match data {
                TensorValue::F32(values) => TensorValue::F32(round_to(&value.tensor.dtype, values)),
                other => other,
            };
            values[value_id.0] = Some(data);
        }

        for input_id in &self.graph.inputs {
            if values[input_id.0].is_none() {
                return Err(ExecutorError::MissingInput {
                    value: *input_id,
                    name: self.graph.values[input_id.0].name.clone(),
                });
            }
        }

        for (position, node_id) in self.topological_order.iter().enumerate() {
            let node = &self.graph.nodes[node_id.0];
            let output_id = node.outputs[0];
            let result = match &node.operation {
                Operation::Input => {
                    if values[output_id.0].is_none() {
                        return Err(ExecutorError::MissingRuntimeValue { value: output_id });
                    }
                    continue;
                }
                Operation::Constant => self.load_constant(output_id)?,
                _ => {
                    let evaluate =
                        |inputs: &[&TensorValue]| evaluate_node(&self.graph, node, inputs);
                    match node.inputs.as_slice() {
                        [a] if self.lifetimes[a.0].last == position => {
                            let input = values[a.0]
                                .take()
                                .ok_or(ExecutorError::MissingRuntimeValue { value: *a })?;
                            self.consume_unary(node, input)?
                        }
                        [a] => evaluate(&[runtime_value(&values, *a)?])?,
                        [a, b] => {
                            evaluate(&[runtime_value(&values, *a)?, runtime_value(&values, *b)?])?
                        }
                        [a, b, c] => evaluate(&[
                            runtime_value(&values, *a)?,
                            runtime_value(&values, *b)?,
                            runtime_value(&values, *c)?,
                        ])?,
                        _ => {
                            let inputs = node
                                .inputs
                                .iter()
                                .map(|value| runtime_value(&values, *value))
                                .collect::<Result<Vec<_>, _>>()?;
                            evaluate(&inputs)?
                        }
                    }
                }
            };
            for id in &node.inputs {
                if self.lifetimes[id.0].last == position {
                    values[id.0] = None;
                }
            }
            if self.lifetimes[output_id.0].last > position {
                values[output_id.0] = Some(result);
            }
        }

        let mut results = Vec::with_capacity(self.graph.outputs.len());
        for (index, &id) in self.graph.outputs.iter().enumerate() {
            // Earlier duplicate returns need independent ownership.
            results.push(if self.graph.outputs[index + 1..].contains(&id) {
                runtime_value(&values, id)?.clone()
            } else {
                values[id.0]
                    .take()
                    .ok_or(ExecutorError::MissingRuntimeValue { value: id })?
            });
        }
        Ok(results)
    }

    /// The last reader owns the input buffer, including for half precision
    /// where operation results must still be rounded at every node.
    fn consume_unary(
        &self,
        node: &Node,
        mut input: TensorValue,
    ) -> Result<TensorValue, ExecutorError> {
        if matches!(
            node.operation,
            Operation::Reshape | Operation::Squeeze | Operation::Unsqueeze
        ) {
            return Ok(input);
        }
        match &mut input {
            TensorValue::F32(data) => {
                let Some(op) = unary_function::<f32>(node) else {
                    return evaluate_node(&self.graph, node, &[&input]);
                };
                for v in data.iter_mut() {
                    *v = op(*v);
                }
                let dtype = &self.graph.values[node.outputs[0].0].tensor.dtype;
                *data = round_to(dtype, std::mem::take(data));
            }
            TensorValue::F64(data) => {
                let Some(op) = unary_function::<f64>(node) else {
                    return evaluate_node(&self.graph, node, &[&input]);
                };
                for v in data {
                    *v = op(*v);
                }
            }
            _ => return evaluate_node(&self.graph, node, &[&input]),
        }
        Ok(input)
    }

    // links: DES-EXE-003
    // satisfies: REQ-EXE-007
    fn load_constant(&self, value_id: ValueId) -> Result<TensorValue, ExecutorError> {
        let value = &self.graph.values[value_id.0];
        match value.data.as_ref() {
            Some(TensorData::Float32(data)) => Ok(TensorValue::F32(data.clone())),
            Some(TensorData::Float64(data)) => Ok(TensorValue::F64(data.clone())),
            Some(TensorData::Int64(data)) => Ok(TensorValue::I64(data.clone())),
            Some(TensorData::Bool(data)) => Ok(TensorValue::Bool(data.clone())),
            Some(TensorData::External(reference)) => {
                let Some(resolver) = &self.resolver else {
                    return Err(ExecutorError::ExternalResolverRequired { value: value_id });
                };
                let bytes = resolver.resolve(reference).map_err(|error| {
                    ExecutorError::ExternalWeightResolution {
                        value: value_id,
                        message: error.to_string(),
                    }
                })?;
                let expected_bytes = usize::try_from(reference.byte_length).map_err(|_| {
                    ExecutorError::InvalidExternalData {
                        value: value_id,
                        message: "byte length overflows usize".to_string(),
                    }
                })?;
                if bytes.len() != expected_bytes {
                    return Err(ExecutorError::InvalidExternalData {
                        value: value_id,
                        message: format!(
                            "resolver returned {} bytes, expected {}",
                            bytes.len(),
                            expected_bytes
                        ),
                    });
                }
                if reference.storage_dtype == WeightStorageDType::Float64 {
                    if bytes.len() % 8 != 0 || bytes.len() / 8 != reference.element_count {
                        return Err(ExecutorError::InvalidExternalData {
                            value: value_id,
                            message: format!(
                                "resolver returned {} bytes, expected {} float64 elements",
                                bytes.len(),
                                reference.element_count
                            ),
                        });
                    }
                    let data = bytes
                        .chunks_exact(8)
                        .map(|chunk| {
                            f64::from_le_bytes(chunk.try_into().expect("eight-byte chunk"))
                        })
                        .collect::<Vec<_>>();
                    if data.iter().any(|value| !value.is_finite()) {
                        return Err(ExecutorError::InvalidExternalData {
                            value: value_id,
                            message: "resolved values must be finite".to_string(),
                        });
                    }
                    return Ok(TensorValue::F64(data));
                }
                let data =
                    match (&reference.storage_dtype, value.tensor.quantization.as_ref()) {
                        (WeightStorageDType::BFloat16, None) => {
                            if bytes.len() % 2 != 0 {
                                return Err(ExecutorError::InvalidExternalData {
                                    value: value_id,
                                    message: "odd byte length for bfloat16".to_string(),
                                });
                            }
                            bytes
                                .chunks_exact(2)
                                .map(|chunk| {
                                    halfprec::bf16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))
                                })
                                .collect::<Vec<_>>()
                        }
                        (WeightStorageDType::Float16, None) => {
                            if bytes.len() % 2 != 0 {
                                return Err(ExecutorError::InvalidExternalData {
                                    value: value_id,
                                    message: "odd byte length for float16".to_string(),
                                });
                            }
                            bytes
                                .chunks_exact(2)
                                .map(|chunk| {
                                    halfprec::f16_to_f32(u16::from_le_bytes([chunk[0], chunk[1]]))
                                })
                                .collect::<Vec<_>>()
                        }
                        (WeightStorageDType::Float32, None) => {
                            if bytes.len() % 4 != 0 {
                                return Err(ExecutorError::InvalidExternalData {
                                    value: value_id,
                                    message: "unaligned byte length for float32".to_string(),
                                });
                            }
                            bytes
                                .chunks_exact(4)
                                .map(|chunk| {
                                    f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]])
                                })
                                .collect::<Vec<_>>()
                        }
                        (storage, Some(crate::types::Quantization::Linear(spec)))
                            if storage.is_integer() =>
                        {
                            dequantize_linear(
                                &bytes,
                                reference.element_count,
                                &value.tensor.shape,
                                &value.tensor.dtype,
                                spec,
                            )
                        }
                        _ => return Err(ExecutorError::InvalidExternalData {
                            value: value_id,
                            message:
                                "reference executor requires float or linearly quantized storage"
                                    .to_string(),
                        }),
                    };
                if data.len() != reference.element_count {
                    return Err(ExecutorError::InvalidExternalData {
                        value: value_id,
                        message: format!(
                            "resolver returned {} elements, expected {}",
                            data.len(),
                            reference.element_count
                        ),
                    });
                }
                if data.iter().any(|value| !value.is_finite()) {
                    return Err(ExecutorError::InvalidExternalData {
                        value: value_id,
                        message: "resolved values must be finite".to_string(),
                    });
                }
                Ok(TensorValue::F32(data))
            }
            None => Err(ExecutorError::MissingConstantData { value: value_id }),
        }
    }
}

/// Unpacks and dequantizes a linearly quantized external weight tensor.
///
/// For `int4`/`uint4`, elements are packed two per byte in row-major order:
/// even element `2 * i` in the low nibble (`byte & 0x0f`) and odd element
/// `2 * i + 1` in the high nibble (`byte >> 4`). `int4` nibbles are 4-bit
/// two's complement (`-8..=7`); when `element_count` is odd, the high nibble of
/// the last byte is ignored.
// links: DES-QNT-002
// satisfies: REQ-QNT-005
// satisfies: REQ-QNT-006
pub(crate) fn dequantize_linear(
    bytes: &[u8],
    element_count: usize,
    shape: &[usize],
    logical_dtype: &DType,
    spec: &crate::types::LinearQuantization,
) -> Vec<f32> {
    let dequantized = kernels::dequantize_linear(
        bytes,
        element_count,
        shape,
        quantized_bits(&spec.storage_dtype),
        quantized_signed(&spec.storage_dtype),
        quant_granularity(&spec.granularity),
        &spec.scales,
        quantization_zero_points(spec),
    );
    round_to(logical_dtype, dequantized)
}

/// Bits per element of a quantized storage type.
pub(crate) fn quantized_bits(storage: &crate::types::QuantizedStorageDType) -> u32 {
    use crate::types::QuantizedStorageDType;
    match storage {
        QuantizedStorageDType::Int4 | QuantizedStorageDType::UInt4 => 4,
        QuantizedStorageDType::Int8 | QuantizedStorageDType::UInt8 => 8,
    }
}

/// Whether a quantized storage type is two's complement.
pub(crate) fn quantized_signed(storage: &crate::types::QuantizedStorageDType) -> bool {
    use crate::types::QuantizedStorageDType;
    matches!(
        storage,
        QuantizedStorageDType::Int4 | QuantizedStorageDType::Int8
    )
}

pub(crate) fn quant_granularity(
    granularity: &crate::types::QuantizationGranularity,
) -> kernels::QuantGranularity {
    use crate::types::QuantizationGranularity;
    match granularity {
        QuantizationGranularity::PerTensor => kernels::QuantGranularity::PerTensor,
        QuantizationGranularity::PerChannel { axis } => {
            kernels::QuantGranularity::PerChannel(*axis)
        }
        QuantizationGranularity::PerBlock { axis, block_size } => {
            kernels::QuantGranularity::PerBlock(*axis, *block_size)
        }
    }
}

/// The zero points that apply: none for symmetric quantization.
pub(crate) fn quantization_zero_points(spec: &crate::types::LinearQuantization) -> &[i32] {
    match (&spec.scheme, &spec.zero_points) {
        (crate::types::QuantizationScheme::Affine, Some(zero_points)) => zero_points,
        _ => &[],
    }
}
