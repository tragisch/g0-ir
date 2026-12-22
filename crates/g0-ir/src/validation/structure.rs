use super::*;

// links: DES-JSON-001
// satisfies: REQ-JSON-004
// links: DES-VAL-001
// satisfies: REQ-VAL-006
pub fn validate_graph(graph: &Graph) -> Result<(), ValidationError> {
    validate_graph_and_order(graph).map(|_| ())
}

/// Validate a graph and retain the same schedule for immediate preparation.
pub(crate) fn validate_graph_and_order(graph: &Graph) -> Result<Vec<NodeId>, ValidationError> {
    if !matches!(graph.opset_version, 1..=5) {
        return Err(ValidationError::UnsupportedOpsetVersion {
            version: graph.opset_version,
        });
    }
    let order = topological_order(graph)?;
    validate_graph_in_order(graph, order.iter().copied())?;
    Ok(order)
}

/// Validate descriptors and operations using an already validated immutable
/// topology. Only runtime models can reuse this order across shape bindings.
#[inline]
pub(crate) fn validate_graph_in_order(
    graph: &Graph,
    order: impl IntoIterator<Item = NodeId>,
) -> Result<(), ValidationError> {
    for value in &graph.values {
        crate::backends::memory::bytes(&value.tensor)
            .map_err(|_| ValidationError::TensorSizeOverflow { value: value.id })?;
    }
    validate_state(graph)?;
    for node_id in order {
        let node = &graph.nodes[node_id.0];
        if node.operation.minimum_opset_version() > graph.opset_version {
            return Err(ValidationError::InvalidAttribute {
                node: node.id,
                name: "opset_version".to_string(),
            });
        }
        expect_inputs(graph, node.id)?;
        match node.operation {
            Operation::Input => {
                expect_outputs(graph, node.id, 1)?;
            }
            Operation::Constant => validate_constant(graph, node.id)?,
            Operation::Add => validate_add(graph, node.id)?,
            Operation::Sub
            | Operation::Mul
            | Operation::Div
            | Operation::Pow
            | Operation::Min
            | Operation::Max => validate_binary_elementwise(graph, node.id)?,
            Operation::Neg
            | Operation::Exp
            | Operation::Sqrt
            | Operation::SiLU
            | Operation::Erf
            | Operation::Log
            | Operation::Abs
            | Operation::Sin
            | Operation::Cos => validate_same_input_output(graph, node.id)?,
            Operation::Clip => validate_clip(graph, node.id)?,
            Operation::ArgMax => validate_argmax(graph, node.id)?,
            Operation::GELU => {
                validate_same_input_output(graph, node.id)?;
                if let Some(value) = graph.nodes[node.id.0].attributes.get("approximate") {
                    if !matches!(value, AttributeValue::String(mode) if mode == "tanh" || mode == "none")
                    {
                        return Err(ValidationError::InvalidAttribute {
                            node: node.id,
                            name: "approximate".to_string(),
                        });
                    }
                }
            }
            Operation::Equal
            | Operation::Less
            | Operation::LessOrEqual
            | Operation::Greater
            | Operation::GreaterOrEqual
            | Operation::And
            | Operation::Or => validate_boolean_binary(graph, node.id)?,
            Operation::Not => validate_not(graph, node.id)?,
            Operation::Cast => validate_cast(graph, node.id)?,
            Operation::Range => validate_range(graph, node.id)?,
            Operation::MatMul => validate_matmul(graph, node.id)?,
            Operation::ReduceMean
            | Operation::ReduceSum
            | Operation::ReduceMax
            | Operation::ReduceMin => validate_reduction(graph, node.id)?,
            Operation::Concat => validate_concat(graph, node.id)?,
            Operation::Gather => validate_gather(graph, node.id)?,
            Operation::Slice => validate_slice(graph, node.id)?,
            Operation::Expand => validate_expand(graph, node.id)?,
            Operation::Squeeze => validate_squeeze(graph, node.id)?,
            Operation::Unsqueeze => validate_unsqueeze(graph, node.id)?,
            Operation::Pad => validate_pad(graph, node.id)?,
            Operation::Where => validate_where(graph, node.id)?,
            Operation::Conv2D => validate_conv2d(graph, node.id)?,
            Operation::MaxPool2D | Operation::AveragePool2D => validate_pool2d(graph, node.id)?,
            Operation::BatchNorm2D => validate_batch_norm2d(graph, node.id)?,
            Operation::LayerNorm | Operation::RMSNorm => validate_norm(graph, node.id)?,
            Operation::ReLU | Operation::Sigmoid | Operation::Tanh => {
                validate_same_input_output(graph, node.id)?
            }
            Operation::Softmax => validate_softmax(graph, node.id)?,
            Operation::MaskedSoftmax => {
                validate_softmax(graph, node.id)?;
                if !matches!(
                    graph.nodes[node.id.0].attributes.get("mask_value"),
                    Some(AttributeValue::Float(value)) if value.is_finite()
                ) {
                    return Err(ValidationError::InvalidAttribute {
                        node: node.id,
                        name: "mask_value".to_string(),
                    });
                }
            }
            Operation::Reshape => validate_reshape(graph, node.id)?,
            Operation::Transpose => validate_transpose(graph, node.id)?,
        }
    }

    for value in graph.inputs.iter().chain(graph.outputs.iter()) {
        if graph.values.get(value.0).is_none() {
            return Err(ValidationError::MissingProducer { value: *value });
        }
    }

    for value in &graph.values {
        validate_quantization(value)?;
        if value
            .producer
            .is_some_and(|producer| graph.nodes.get(producer.0).is_none())
        {
            return Err(ValidationError::MissingProducer { value: value.id });
        }
        if value.data.is_some() {
            let Some(producer) = value.producer else {
                return Err(ValidationError::ConstantDataOnNonConstant { value: value.id });
            };
            let Some(node) = graph.nodes.get(producer.0) else {
                return Err(ValidationError::MissingProducer { value: value.id });
            };
            if node.operation != Operation::Constant {
                return Err(ValidationError::ConstantDataOnNonConstant { value: value.id });
            }
        }
    }

    Ok(())
}

/// Validates the graph and resolves every external constant through `resolver`.
///
/// Plain [`validate_graph`] intentionally performs no I/O, which keeps schema
/// checks useful for inspection and tooling. This function is the explicit
/// execution-time validation boundary for package-backed graphs.
// links: DES-VAL-004
// satisfies: REQ-VAL-009
pub fn validate_graph_with_resolver<R: WeightResolver>(
    graph: &Graph,
    resolver: &R,
) -> Result<(), ValidationError> {
    validate_graph(graph)?;
    for value in &graph.values {
        let Some(TensorData::External(reference)) = &value.data else {
            continue;
        };
        resolver
            .resolve(reference)
            .map_err(|error| ValidationError::ExternalWeightResolution {
                value: value.id,
                message: error.to_string(),
            })?;
    }
    Ok(())
}

// links: DES-VAL-003
// satisfies: REQ-VAL-008
fn validate_quantization(value: &crate::graph::Value) -> Result<(), ValidationError> {
    let Some(quantization) = &value.tensor.quantization else {
        return Ok(());
    };

    if matches!(
        value.data,
        Some(
            TensorData::Float32(_)
                | TensorData::Float64(_)
                | TensorData::Int64(_)
                | TensorData::Bool(_)
        )
    ) {
        return Err(ValidationError::QuantizedConstantDataUnsupported { value: value.id });
    }

    match quantization {
        Quantization::Legacy(_) => Ok(()),
        Quantization::Linear(spec) => validate_linear_quantization(value, spec),
    }
}

// links: DES-QNT-001
// satisfies: REQ-QNT-002
// satisfies: REQ-QNT-003
fn validate_linear_quantization(
    value: &crate::graph::Value,
    spec: &LinearQuantization,
) -> Result<(), ValidationError> {
    if !matches!(
        value.tensor.dtype,
        DType::Float16 | DType::BFloat16 | DType::Float32
    ) {
        return Err(ValidationError::InvalidQuantizationDType {
            value: value.id,
            dtype: value.tensor.dtype.clone(),
        });
    }
    if spec
        .scales
        .iter()
        .any(|scale| !scale.is_finite() || *scale <= 0.0)
    {
        return Err(ValidationError::InvalidQuantizationScale { value: value.id });
    }

    let parameter_count =
        match &spec.granularity {
            QuantizationGranularity::PerTensor => 1,
            QuantizationGranularity::PerChannel { axis } => {
                *value
                    .tensor
                    .shape
                    .get(*axis)
                    .ok_or(ValidationError::InvalidQuantizationAxis {
                        value: value.id,
                        axis: *axis,
                        rank: value.tensor.shape.len(),
                    })?
            }
            QuantizationGranularity::PerBlock { axis, block_size } => {
                if *block_size == 0 {
                    return Err(ValidationError::InvalidQuantizationBlockSize { value: value.id });
                }
                let axis_dimension = *value.tensor.shape.get(*axis).ok_or(
                    ValidationError::InvalidQuantizationAxis {
                        value: value.id,
                        axis: *axis,
                        rank: value.tensor.shape.len(),
                    },
                )?;
                let blocks = axis_dimension.div_ceil(*block_size);
                value
                    .tensor
                    .shape
                    .iter()
                    .enumerate()
                    .filter(|(index, _)| *index != *axis)
                    .map(|(_, dimension)| *dimension)
                    .product::<usize>()
                    * blocks
            }
        };

    if spec.scales.len() != parameter_count {
        return Err(ValidationError::InvalidQuantizationParameterCount {
            value: value.id,
            parameter: "scales",
            expected: parameter_count,
            actual: spec.scales.len(),
        });
    }

    match (&spec.scheme, &spec.zero_points) {
        (QuantizationScheme::Symmetric, None) => Ok(()),
        (QuantizationScheme::Symmetric, Some(_)) => {
            Err(ValidationError::InvalidQuantizationZeroPoint { value: value.id })
        }
        (QuantizationScheme::Affine, None) => {
            Err(ValidationError::InvalidQuantizationZeroPoint { value: value.id })
        }
        (QuantizationScheme::Affine, Some(zero_points)) => {
            if zero_points.len() != parameter_count {
                return Err(ValidationError::InvalidQuantizationParameterCount {
                    value: value.id,
                    parameter: "zero_points",
                    expected: parameter_count,
                    actual: zero_points.len(),
                });
            }
            if zero_points
                .iter()
                .any(|zero_point| !spec.storage_dtype.zero_point_range().contains(zero_point))
            {
                return Err(ValidationError::InvalidQuantizationZeroPoint { value: value.id });
            }
            Ok(())
        }
    }
}

/// Validates the executable profile shared by the Rust backend and the
/// reference executor's emitted-code checks: arithmetic runs on `float32` or
/// `float64` (one float type per node), integer `Add`/`Sub`/`Mul`, and data
/// movement on every executable element type. The name predates `float64`
/// support.
pub fn validate_executable_f32_graph(graph: &Graph) -> Result<(), ValidationError> {
    validate_executable_f32_graph_with(graph, false)
}

/// Like [`validate_executable_f32_graph`]; with `packed_weights`, `float32`
/// constants may also be linearly quantized external weights, which the Rust
/// emitter embeds in packed form (`emit_rust_with_packed_weights`).
// links: DES-RUST-004
// satisfies: REQ-RUST-010
// links: DES-VAL-003
// satisfies: REQ-VAL-008
pub(crate) fn validate_executable_f32_graph_with(
    graph: &Graph,
    packed_weights: bool,
) -> Result<(), ValidationError> {
    validate_graph(graph)?;
    let packed = |value: ValueId| packed_weights && is_packed_quantized_constant(graph, value);

    if graph.outputs.is_empty() {
        return Err(ValidationError::ExecutableRequiresSingleOutput);
    }

    for node in &graph.nodes {
        // Data-movement operations accept every executable element type;
        // `Add`, `Sub`, and `Mul` also accept integers; everything else is
        // float32 arithmetic.
        let any_element = node.operation.accepts_any_element();
        let integer_arithmetic = node.operation.integer_arithmetic();
        for value in node.inputs.iter().chain(node.outputs.iter()) {
            let index_output = node.operation == Operation::ArgMax && node.outputs.contains(value);
            let allowed = match graph.values[value.0].tensor.dtype {
                DType::Float32 | DType::Float64 => true,
                DType::Int64 if index_output => true,
                DType::Int32 | DType::Int64 => any_element || integer_arithmetic,
                DType::Bool => any_element,
                _ => false,
            };
            if !allowed {
                return Err(ValidationError::UnsupportedExecutableDType { value: *value });
            }
            if graph.values[value.0].tensor.quantization.is_some() && !packed(*value) {
                return Err(ValidationError::UnsupportedExecutableQuantization { value: *value });
            }
        }

        if node.operation == Operation::Constant
            && !packed(node.outputs[0])
            && !matches!(
                graph.values[node.outputs[0].0].data,
                Some(
                    TensorData::Float32(_)
                        | TensorData::Float64(_)
                        | TensorData::Int64(_)
                        | TensorData::Bool(_)
                )
            )
        {
            return Err(ValidationError::MissingConstantData {
                value: node.outputs[0],
            });
        }

        if matches!(
            node.operation,
            Operation::Softmax | Operation::MaskedSoftmax
        ) && !matches!(
            node.attributes.get("axis"),
            None | Some(AttributeValue::Int(_))
        ) {
            return Err(ValidationError::UnsupportedExecutableSoftmaxAxis { node: node.id });
        }
    }

    Ok(())
}

/// A `float32` constant whose data is an external, linearly quantized
/// integer tensor.
pub(crate) fn is_packed_quantized_constant(graph: &Graph, value: ValueId) -> bool {
    let value = &graph.values[value.0];
    value.tensor.dtype == DType::Float32
        && matches!(
            value.tensor.quantization,
            Some(crate::types::Quantization::Linear(_))
        )
        && value
            .producer
            .is_some_and(|producer| graph.nodes[producer.0].operation == Operation::Constant)
        && matches!(
            &value.data,
            Some(TensorData::External(reference)) if reference.storage_dtype.is_integer()
        )
}

/// Returns a deterministic topological node order for a structurally valid graph.
// links: DES-VAL-001
// satisfies: REQ-VAL-001
// satisfies: REQ-VAL-002
// satisfies: REQ-VAL-003
pub fn topological_order(graph: &Graph) -> Result<Vec<NodeId>, ValidationError> {
    for (field, ports) in [("inputs", &graph.inputs), ("outputs", &graph.outputs)] {
        for (index, &ValueId(id)) in ports.iter().enumerate() {
            if id >= graph.values.len() {
                return Err(ValidationError::InvalidGraphReference { field, index, id });
            }
        }
    }
    for (index, value) in graph.values.iter().enumerate() {
        if value.id.0 != index {
            return Err(ValidationError::InvalidGraphReference {
                field: "values",
                index,
                id: value.id.0,
            });
        }
    }
    let mut dependents = vec![Vec::<NodeId>::new(); graph.nodes.len()];
    let mut incoming = vec![0usize; graph.nodes.len()];

    for (index, node) in graph.nodes.iter().enumerate() {
        if node.id.0 != index {
            return Err(ValidationError::InvalidGraphReference {
                field: "nodes",
                index,
                id: node.id.0,
            });
        }
        for output in &node.outputs {
            let value = graph
                .values
                .get(output.0)
                .ok_or(ValidationError::UnknownOutput {
                    node: node.id,
                    value: *output,
                })?;
            if value.producer != Some(node.id) {
                return Err(ValidationError::MissingProducer { value: *output });
            }
        }

        for input in &node.inputs {
            let value = graph
                .values
                .get(input.0)
                .ok_or(ValidationError::UnknownInput {
                    node: node.id,
                    value: *input,
                })?;
            let producer = value
                .producer
                .ok_or(ValidationError::MissingProducer { value: *input })?;
            if producer.0 >= graph.nodes.len() {
                return Err(ValidationError::MissingProducer { value: *input });
            }
            if producer == node.id {
                return Err(ValidationError::Cycle);
            }
            dependents[producer.0].push(node.id);
            incoming[node.id.0] += 1;
        }
    }

    let mut ready = incoming
        .iter()
        .enumerate()
        .filter_map(|(index, count)| (*count == 0).then_some(NodeId(index)))
        .collect::<VecDeque<_>>();
    let mut order = Vec::with_capacity(graph.nodes.len());

    while let Some(node) = ready.pop_front() {
        order.push(node);
        for dependent in &dependents[node.0] {
            incoming[dependent.0] -= 1;
            if incoming[dependent.0] == 0 {
                ready.push_back(*dependent);
            }
        }
    }

    if order.len() == graph.nodes.len() {
        Ok(order)
    } else {
        Err(ValidationError::Cycle)
    }
}

// links: DES-VAL-002
// satisfies: REQ-VAL-004
fn validate_constant(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    expect_outputs(graph, node, 1)?;

    let value_id = graph.nodes[node.0].outputs[0];
    let value = &graph.values[value_id.0];
    match &value.data {
        None => {}
        Some(TensorData::Float32(values)) => {
            if value.tensor.dtype != DType::Float32 {
                return Err(ValidationError::InvalidConstantDataType { value: value_id });
            }
            let expected = element_count(&value.tensor.shape);
            if values.len() != expected {
                return Err(ValidationError::InvalidConstantDataLength {
                    value: value_id,
                    expected,
                    actual: values.len(),
                });
            }
            if values.iter().any(|value| !value.is_finite()) {
                return Err(ValidationError::NonFiniteConstantData { value: value_id });
            }
        }
        Some(TensorData::Float64(values)) => {
            if value.tensor.dtype != DType::Float64 {
                return Err(ValidationError::InvalidConstantDataType { value: value_id });
            }
            expect_data_length(value, values.len())?;
            if values.iter().any(|value| !value.is_finite()) {
                return Err(ValidationError::NonFiniteConstantData { value: value_id });
            }
        }
        Some(TensorData::Int64(values)) => {
            let fits = match value.tensor.dtype {
                DType::Int64 => true,
                DType::Int32 => values.iter().all(|value| i32::try_from(*value).is_ok()),
                _ => false,
            };
            if !fits {
                return Err(ValidationError::InvalidConstantDataType { value: value_id });
            }
            expect_data_length(value, values.len())?;
        }
        Some(TensorData::Bool(values)) => {
            if value.tensor.dtype != DType::Bool {
                return Err(ValidationError::InvalidConstantDataType { value: value_id });
            }
            expect_data_length(value, values.len())?;
        }
        Some(TensorData::External(reference)) => {
            validate_external_constant(value, reference)?;
        }
    }

    Ok(())
}

fn expect_data_length(value: &crate::graph::Value, actual: usize) -> Result<(), ValidationError> {
    let expected = element_count(&value.tensor.shape);
    if actual != expected {
        return Err(ValidationError::InvalidConstantDataLength {
            value: value.id,
            expected,
            actual,
        });
    }
    Ok(())
}

// links: DES-VAL-002
// satisfies: REQ-VAL-005
// links: DES-WGT-001
// satisfies: REQ-WGT-007
fn validate_external_constant(
    value: &crate::graph::Value,
    reference: &crate::graph::ExternalTensorData,
) -> Result<(), ValidationError> {
    if reference.package.is_empty() {
        return Err(ValidationError::InvalidExternalPackageReference { value: value.id });
    }

    let expected_elements = element_count(&value.tensor.shape);
    if reference.element_count != expected_elements {
        return Err(ValidationError::InvalidExternalElementCount {
            value: value.id,
            expected: expected_elements,
            actual: reference.element_count,
        });
    }

    let expected_bytes = reference
        .storage_dtype
        .bytes_for_elements(reference.element_count)
        .expect("validated tensor element count fits into usize") as u64;
    if reference.byte_length != expected_bytes {
        return Err(ValidationError::InvalidExternalDataLength {
            value: value.id,
            expected: expected_bytes,
            actual: reference.byte_length,
        });
    }

    let compatible = match (
        &reference.storage_dtype,
        &value.tensor.dtype,
        &value.tensor.quantization,
    ) {
        (WeightStorageDType::Float16, DType::Float16, None)
        | (WeightStorageDType::BFloat16, DType::BFloat16, None)
        | (WeightStorageDType::Float32, DType::Float32, None)
        | (WeightStorageDType::Float64, DType::Float64, None) => true,
        (storage_dtype, _, Some(Quantization::Linear(spec)))
            if storage_dtype.is_integer()
                && spec.storage_dtype.as_str() == storage_dtype.as_str() =>
        {
            true
        }
        _ => false,
    };
    if !compatible {
        return Err(ValidationError::InvalidExternalStorageDType {
            value: value.id,
            storage_dtype: reference.storage_dtype.clone(),
        });
    }

    Ok(())
}
