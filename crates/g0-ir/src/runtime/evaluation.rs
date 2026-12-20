use super::*;

/// Element types a [`TensorValue`] can hold, used to share generic
/// data-movement code across `f32`, `f64`, `i64`, and `bool`.
trait Element: Copy {
    fn view(value: &TensorValue) -> Option<&[Self]>;
    fn wrap(values: Vec<Self>) -> TensorValue;
}

impl Element for f64 {
    fn view(value: &TensorValue) -> Option<&[Self]> {
        value.as_f64()
    }
    fn wrap(values: Vec<Self>) -> TensorValue {
        TensorValue::F64(values)
    }
}

impl Element for f32 {
    fn view(value: &TensorValue) -> Option<&[Self]> {
        value.as_f32()
    }
    fn wrap(values: Vec<Self>) -> TensorValue {
        TensorValue::F32(values)
    }
}

impl Element for i64 {
    fn view(value: &TensorValue) -> Option<&[Self]> {
        value.as_i64()
    }
    fn wrap(values: Vec<Self>) -> TensorValue {
        TensorValue::I64(values)
    }
}

impl Element for bool {
    fn view(value: &TensorValue) -> Option<&[Self]> {
        value.as_bool()
    }
    fn wrap(values: Vec<Self>) -> TensorValue {
        TensorValue::Bool(values)
    }
}

/// Runs a generic expression for whichever element type `$value` holds and
/// wraps the result in the same variant.
macro_rules! for_each_element {
    ($value:expr, $element:ident => $body:expr) => {
        match $value {
            TensorValue::F32(_) => {
                type $element = f32;
                $body
            }
            TensorValue::F64(_) => {
                type $element = f64;
                $body
            }
            TensorValue::I64(_) => {
                type $element = i64;
                $body
            }
            TensorValue::Bool(_) => {
                type $element = bool;
                $body
            }
        }
    };
}

/// Evaluates one non-source node on typed runtime buffers.
///
/// The optimizer uses the same function for constant folding, so folded and
/// executed results share one set of numerics.
// links: DES-NUM-002
// satisfies: REQ-NUM-004
pub(crate) fn evaluate_node(
    graph: &Graph,
    node: &Node,
    inputs: &[&TensorValue],
) -> Result<TensorValue, ExecutorError> {
    let output = evaluate_node_typed(graph, node, inputs)?;
    // 16-bit tensors are emulated: the operation ran in f32, the result is
    // rounded to the output type.
    Ok(match output {
        TensorValue::F32(values) => TensorValue::F32(round_to(
            &graph.values[node.outputs[0].0].tensor.dtype,
            values,
        )),
        other => other,
    })
}

/// Rounds `values` to the grid of a 16-bit float dtype; other dtypes pass.
// links: DES-NUM-002
// satisfies: REQ-NUM-004
pub(super) fn round_to(dtype: &DType, mut values: Vec<f32>) -> Vec<f32> {
    let round: Option<fn(f32) -> f32> = match dtype {
        DType::BFloat16 => Some(halfprec::round_bf16),
        DType::Float16 => Some(halfprec::round_f16),
        _ => None,
    };
    if let Some(round) = round {
        for value in &mut values {
            *value = round(*value);
        }
    }
    values
}

/// Integer arithmetic, comparisons, logic, casts, and data movement on every
/// element type; float arithmetic goes to [`evaluate_float`].
// links: DES-NUM-004
// satisfies: REQ-NUM-006
// satisfies: REQ-NUM-007
fn evaluate_node_typed(
    graph: &Graph,
    node: &Node,
    inputs: &[&TensorValue],
) -> Result<TensorValue, ExecutorError> {
    let shape = |index: usize| graph.values[node.inputs[index].0].tensor.shape.as_slice();
    let output_shape = graph.values[node.outputs[0].0].tensor.shape.as_slice();
    let unsupported = || ExecutorError::UnsupportedOperation {
        node: node.id,
        operation: node.operation.clone(),
    };
    // Data-movement operations keep the element type of their data operand.
    let mismatch = || ExecutorError::InvalidAttribute {
        node: node.id,
        name: format!("operand types ({})", inputs[0].kind()),
    };

    let output = match &node.operation {
        Operation::Input | Operation::Constant => return Err(unsupported()),
        Operation::Add | Operation::Sub | Operation::Mul
            if matches!(
                (inputs[0], inputs[1]),
                (TensorValue::I64(_), TensorValue::I64(_))
            ) =>
        {
            let (TensorValue::I64(left), TensorValue::I64(right)) = (inputs[0], inputs[1]) else {
                unreachable!("matched integer operands")
            };
            let narrow = graph.values[node.outputs[0].0].tensor.dtype == DType::Int32;
            let operation = match node.operation {
                Operation::Add if narrow => kernels::add_i32,
                Operation::Sub if narrow => kernels::sub_i32,
                Operation::Mul if narrow => kernels::mul_i32,
                Operation::Add => kernels::add_i64,
                Operation::Sub => kernels::sub_i64,
                Operation::Mul => kernels::mul_i64,
                _ => return Err(unsupported()),
            };
            TensorValue::I64(kernels::broadcast_binary(
                left,
                shape(0),
                right,
                shape(1),
                output_shape,
                operation,
            ))
        }
        Operation::Equal
        | Operation::Less
        | Operation::LessOrEqual
        | Operation::Greater
        | Operation::GreaterOrEqual => {
            macro_rules! compare {
                ($left:expr, $right:expr) => {
                    kernels::broadcast_map(
                        $left,
                        shape(0),
                        $right,
                        shape(1),
                        output_shape,
                        match node.operation {
                            Operation::Equal => kernels::equal,
                            Operation::Less => kernels::less,
                            Operation::LessOrEqual => kernels::less_or_equal,
                            Operation::Greater => kernels::greater,
                            _ => kernels::greater_or_equal,
                        },
                    )
                };
            }
            TensorValue::Bool(match (inputs[0], inputs[1]) {
                (TensorValue::F32(left), TensorValue::F32(right)) => compare!(left, right),
                (TensorValue::F64(left), TensorValue::F64(right)) => compare!(left, right),
                (TensorValue::I64(left), TensorValue::I64(right)) => compare!(left, right),
                (TensorValue::Bool(left), TensorValue::Bool(right)) => compare!(left, right),
                _ => return Err(mismatch()),
            })
        }
        Operation::And | Operation::Or => {
            let left = inputs[0].as_bool().ok_or_else(mismatch)?;
            let right = inputs[1].as_bool().ok_or_else(mismatch)?;
            let operation = if node.operation == Operation::And {
                kernels::and
            } else {
                kernels::or
            };
            TensorValue::Bool(kernels::broadcast_map(
                left,
                shape(0),
                right,
                shape(1),
                output_shape,
                operation,
            ))
        }
        Operation::Not => TensorValue::Bool(
            inputs[0]
                .as_bool()
                .ok_or_else(mismatch)?
                .iter()
                .map(|value| !value)
                .collect(),
        ),
        Operation::Cast => cast(inputs[0], &graph.values[node.outputs[0].0].tensor.dtype),
        Operation::Range => {
            let number = |name: &str| match node.attributes.get(name) {
                Some(AttributeValue::Int(value)) => Ok(*value as f64),
                Some(AttributeValue::Float(value)) => Ok(*value),
                _ => Err(invalid_attribute(node, name)),
            };
            let length = output_shape[0];
            match graph.values[node.outputs[0].0].tensor.dtype {
                DType::Float32 | DType::BFloat16 | DType::Float16 => TensorValue::F32(
                    kernels::range_float(number("start")?, number("delta")?, length),
                ),
                DType::Float64 => TensorValue::F64(kernels::range_float(
                    number("start")?,
                    number("delta")?,
                    length,
                )),
                _ => {
                    let integer = |name: &str| {
                        node.attributes
                            .get(name)
                            .and_then(crate::graph::range_integer)
                            .ok_or_else(|| invalid_attribute(node, name))
                    };
                    TensorValue::I64(kernels::range_i64(
                        integer("start")?,
                        integer("delta")?,
                        length,
                    ))
                }
            }
        }
        Operation::Reshape | Operation::Squeeze | Operation::Unsqueeze => inputs[0].clone(),
        Operation::Transpose => {
            let perm = attribute_usizes(node, "perm")?;
            for_each_element!(inputs[0], E => E::wrap(kernels::transpose(
                E::view(inputs[0]).ok_or_else(mismatch)?,
                shape(0),
                &perm,
                output_shape,
            )))
        }
        Operation::Concat => {
            let axis = normalize_axis(attribute_int(node, "axis")?, output_shape.len())
                .ok_or_else(|| invalid_attribute(node, "axis"))?;
            for_each_element!(inputs[0], E => {
                let parts = inputs
                    .iter()
                    .enumerate()
                    .map(|(index, data)| E::view(data).map(|data| (data, shape(index))))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(mismatch)?;
                E::wrap(kernels::concat(&parts, axis, output_shape))
            })
        }
        Operation::Gather => {
            let axis = normalize_axis(attribute_int(node, "axis")?, shape(0).len())
                .ok_or_else(|| invalid_attribute(node, "axis"))?;
            let indices = inputs[1]
                .as_i64()
                .ok_or_else(|| ExecutorError::InvalidIndices {
                    node: node.id,
                    message: "indices must be int32 or int64".to_string(),
                })?;
            let out_of_range = || ExecutorError::InvalidIndices {
                node: node.id,
                message: "index out of range".to_string(),
            };
            for_each_element!(inputs[0], E => E::wrap(
                kernels::gather(E::view(inputs[0]).ok_or_else(mismatch)?, shape(0), indices, axis)
                    .ok_or_else(out_of_range)?,
            ))
        }
        Operation::Slice => {
            let rank = shape(0).len();
            let starts = attribute_ints(node, "starts")?;
            let axes = match node.attributes.get("axes") {
                Some(AttributeValue::Ints(axes)) => axes
                    .iter()
                    .map(|axis| normalize_axis(*axis, rank))
                    .collect::<Option<Vec<_>>>()
                    .ok_or_else(|| invalid_attribute(node, "axes"))?,
                None => (0..starts.len()).collect(),
                Some(_) => return Err(invalid_attribute(node, "axes")),
            };
            let steps = match node.attributes.get("steps") {
                Some(AttributeValue::Ints(steps)) => steps.clone(),
                None => vec![1; starts.len()],
                Some(_) => return Err(invalid_attribute(node, "steps")),
            };
            let plan = kernels::slice_plan(shape(0), starts, &axes, &steps);
            for_each_element!(inputs[0], E => E::wrap(kernels::slice(
                E::view(inputs[0]).ok_or_else(mismatch)?,
                shape(0),
                &plan,
                output_shape,
            )))
        }
        Operation::Expand => for_each_element!(inputs[0], E => E::wrap(kernels::expand(
            E::view(inputs[0]).ok_or_else(mismatch)?,
            shape(0),
            output_shape,
        ))),
        Operation::Pad => {
            let pads = attribute_usizes(node, "pads")?;
            let value = attribute_float(node, "value", 0.0)?;
            match inputs[0] {
                TensorValue::F32(data) => {
                    TensorValue::F32(kernels::pad(data, shape(0), &pads, value, output_shape))
                }
                TensorValue::F64(data) => {
                    let value = attribute_float(node, "value", 0.0f64)?;
                    TensorValue::F64(kernels::pad(data, shape(0), &pads, value, output_shape))
                }
                TensorValue::I64(data) => TensorValue::I64(kernels::pad(
                    data,
                    shape(0),
                    &pads,
                    value as i64,
                    output_shape,
                )),
                TensorValue::Bool(data) => TensorValue::Bool(kernels::pad(
                    data,
                    shape(0),
                    &pads,
                    value != 0.0,
                    output_shape,
                )),
            }
        }
        Operation::Where => {
            let condition = inputs[0].as_bool().ok_or_else(mismatch)?;
            for_each_element!(inputs[1], E => E::wrap(kernels::where_select(
                condition,
                shape(0),
                E::view(inputs[1]).ok_or_else(mismatch)?,
                shape(1),
                E::view(inputs[2]).ok_or_else(mismatch)?,
                shape(2),
                output_shape,
            )))
        }
        // Every remaining operation is float arithmetic; its first operand
        // decides the precision.
        _ if matches!(inputs.first(), Some(TensorValue::F64(_))) => {
            evaluate_float::<f64>(graph, node, inputs)?
        }
        _ => evaluate_float::<f32>(graph, node, inputs)?,
    };

    if output.len() != element_count(output_shape) {
        return Err(ExecutorError::ExecutionShapeMismatch {
            node: node.id,
            expected: output_shape.to_vec(),
            actual: vec![output.len()],
        });
    }
    Ok(output)
}

/// Float arithmetic in `F` (`f32` for `float32` and the emulated 16-bit
/// types, `f64` for `float64`).
// links: DES-NUM-003
// satisfies: REQ-NUM-005
// satisfies: REQ-NUM-014
fn evaluate_float<F: kernels::Float + Element>(
    graph: &Graph,
    node: &Node,
    inputs: &[&TensorValue],
) -> Result<TensorValue, ExecutorError> {
    let shape = |index: usize| graph.values[node.inputs[index].0].tensor.shape.as_slice();
    let output_shape = graph.values[node.outputs[0].0].tensor.shape.as_slice();
    let unsupported = || ExecutorError::UnsupportedOperation {
        node: node.id,
        operation: node.operation.clone(),
    };
    let float = |index: usize| {
        F::view(inputs[index]).ok_or_else(|| ExecutorError::UnsupportedDType {
            value: node.inputs[index],
            dtype: graph.values[node.inputs[index].0].tensor.dtype.clone(),
        })
    };
    Ok(match &node.operation {
        Operation::Add | Operation::Sub | Operation::Mul | Operation::Div => {
            let operation = match node.operation {
                Operation::Add => kernels::add,
                Operation::Sub => kernels::sub,
                Operation::Mul => kernels::mul,
                _ => kernels::div,
            };
            F::wrap(kernels::broadcast_binary(
                float(0)?,
                shape(0),
                float(1)?,
                shape(1),
                output_shape,
                operation,
            ))
        }
        Operation::ReLU
        | Operation::Sigmoid
        | Operation::Tanh
        | Operation::Neg
        | Operation::Exp
        | Operation::Sqrt
        | Operation::GELU
        | Operation::SiLU
        | Operation::Erf
        | Operation::Log
        | Operation::Abs
        | Operation::Sin
        | Operation::Cos => F::wrap(kernels::unary(
            float(0)?,
            unary_function(node).expect("unary operation"),
        )),
        Operation::Pow | Operation::Min | Operation::Max => {
            let operation = match node.operation {
                Operation::Pow => kernels::pow,
                Operation::Min => kernels::minimum,
                _ => kernels::maximum,
            };
            F::wrap(kernels::broadcast_binary(
                float(0)?,
                shape(0),
                float(1)?,
                shape(1),
                output_shape,
                operation,
            ))
        }
        Operation::Clip => {
            let low = clip_bound(node, "min", F::NEG_INFINITY)?;
            let high = clip_bound(node, "max", F::INFINITY)?;
            F::wrap(kernels::unary(float(0)?, |value| {
                kernels::clip(value, low, high)
            }))
        }
        Operation::ArgMax => {
            let axis = normalize_axis(attribute_int(node, "axis")?, shape(0).len())
                .ok_or_else(|| invalid_attribute(node, "axis"))?;
            TensorValue::I64(kernels::argmax(float(0)?, shape(0), axis))
        }
        Operation::MatMul => F::wrap(kernels::matmul(
            float(0)?,
            shape(0),
            float(1)?,
            shape(1),
            output_shape,
        )),
        Operation::ReduceMean
        | Operation::ReduceSum
        | Operation::ReduceMax
        | Operation::ReduceMin => {
            let axes = normalize_axes(attribute_ints(node, "axes")?, shape(0).len())
                .ok_or_else(|| invalid_attribute(node, "axes"))?;
            let keepdims = attribute_bool(node, "keepdims", true)?;
            let reduction = match node.operation {
                Operation::ReduceMean => kernels::Reduction::Mean,
                Operation::ReduceSum => kernels::Reduction::Sum,
                Operation::ReduceMin => kernels::Reduction::Min,
                _ => kernels::Reduction::Max,
            };
            F::wrap(
                kernels::reduce(float(0)?, shape(0), &axes, keepdims, reduction).ok_or_else(
                    || ExecutorError::InvalidReduction {
                        node: node.id,
                        operation: node.operation.clone(),
                        message: "cannot reduce over an empty dimension".to_string(),
                    },
                )?,
            )
        }
        Operation::Softmax => {
            let rank = shape(0).len();
            let axis = match node.attributes.get("axis") {
                None => rank.checked_sub(1),
                Some(AttributeValue::Int(axis)) => normalize_axis(*axis, rank),
                Some(_) => None,
            }
            .ok_or_else(|| invalid_attribute(node, "axis"))?;
            F::wrap(kernels::softmax(float(0)?, shape(0), axis))
        }
        Operation::MaskedSoftmax => {
            let rank = shape(0).len();
            let axis = match node.attributes.get("axis") {
                None => rank.checked_sub(1),
                Some(AttributeValue::Int(axis)) => normalize_axis(*axis, rank),
                Some(_) => None,
            }
            .ok_or_else(|| invalid_attribute(node, "axis"))?;
            let mask_value = attribute_float(node, "mask_value", F::NAN)?;
            F::wrap(kernels::masked_softmax(
                float(0)?,
                shape(0),
                axis,
                mask_value,
            ))
        }
        Operation::Conv2D => F::wrap(kernels::conv2d(
            float(0)?,
            shape(0),
            float(1)?,
            shape(1),
            if inputs.len() > 2 {
                Some(float(2)?)
            } else {
                None
            },
            attribute_array(node, "strides", [1, 1])?,
            attribute_array(node, "pads", [0, 0, 0, 0])?,
            attribute_array(node, "dilations", [1, 1])?,
            attribute_array(node, "groups", [1])?[0],
            output_shape,
        )),
        Operation::MaxPool2D | Operation::AveragePool2D => {
            let kernel = attribute_array(node, "kernel", [0, 0])?;
            let pool = match node.operation {
                Operation::MaxPool2D => kernels::Pool::Max,
                _ if attribute_bool(node, "count_include_pad", false)? => {
                    kernels::Pool::AverageIncludePad
                }
                _ => kernels::Pool::Average,
            };
            F::wrap(kernels::pool2d(
                float(0)?,
                shape(0),
                kernel,
                attribute_array(node, "strides", kernel)?,
                attribute_array(node, "pads", [0, 0, 0, 0])?,
                pool,
                output_shape,
            ))
        }
        Operation::BatchNorm2D => F::wrap(kernels::batch_norm2d(
            float(0)?,
            shape(0),
            float(1)?,
            float(2)?,
            float(3)?,
            float(4)?,
            attribute_float(node, "epsilon", F::from_f64(1e-5))?,
        )),
        Operation::LayerNorm | Operation::RMSNorm => {
            let normalized = attribute_usizes(node, "normalized_shape")?;
            let group_size = element_count(&normalized);
            let epsilon = attribute_float(node, "epsilon", F::from_f64(1e-5))?;
            let scale = if inputs.len() > 1 {
                Some(float(1)?)
            } else {
                None
            };
            F::wrap(if node.operation == Operation::LayerNorm {
                let bias = if inputs.len() > 2 {
                    Some(float(2)?)
                } else {
                    None
                };
                kernels::layer_norm(float(0)?, group_size, scale, bias, epsilon)
            } else {
                kernels::rms_norm(float(0)?, group_size, scale, epsilon)
            })
        }
        _ => return Err(unsupported()),
    })
}

pub(super) fn runtime_value(
    values: &[Option<TensorValue>],
    id: ValueId,
) -> Result<&TensorValue, ExecutorError> {
    values
        .get(id.0)
        .and_then(Option::as_ref)
        .ok_or(ExecutorError::MissingRuntimeValue { value: id })
}

fn invalid_attribute(node: &Node, name: &str) -> ExecutorError {
    ExecutorError::InvalidAttribute {
        node: node.id,
        name: name.to_string(),
    }
}

fn attribute_ints<'a>(node: &'a Node, name: &str) -> Result<&'a [i64], ExecutorError> {
    match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Ok(values),
        _ => Err(invalid_attribute(node, name)),
    }
}

fn attribute_usizes(node: &Node, name: &str) -> Result<Vec<usize>, ExecutorError> {
    attribute_ints(node, name)?
        .iter()
        .map(|value| usize::try_from(*value).map_err(|_| invalid_attribute(node, name)))
        .collect()
}

/// Reads a fixed-size non-negative integer attribute. A scalar integer is
/// accepted for single-element arrays such as `groups`.
fn attribute_array<const N: usize>(
    node: &Node,
    name: &str,
    default: [usize; N],
) -> Result<[usize; N], ExecutorError> {
    let values = match node.attributes.get(name) {
        None => return Ok(default),
        Some(AttributeValue::Int(value)) if N == 1 => vec![*value],
        Some(AttributeValue::Ints(values)) => values.clone(),
        Some(_) => return Err(invalid_attribute(node, name)),
    };
    if values.len() != N {
        return Err(invalid_attribute(node, name));
    }
    let mut output = [0; N];
    for (slot, value) in output.iter_mut().zip(values) {
        *slot = usize::try_from(value).map_err(|_| invalid_attribute(node, name))?;
    }
    Ok(output)
}

fn attribute_int(node: &Node, name: &str) -> Result<i64, ExecutorError> {
    match node.attributes.get(name) {
        Some(AttributeValue::Int(value)) => Ok(*value),
        _ => Err(invalid_attribute(node, name)),
    }
}

/// A finite float attribute, rounded to `F`.
fn attribute_float<F: kernels::Float>(
    node: &Node,
    name: &str,
    default: F,
) -> Result<F, ExecutorError> {
    match node.attributes.get(name) {
        None => Ok(default),
        Some(AttributeValue::Float(value)) if value.is_finite() => Ok(F::from_f64(*value)),
        Some(AttributeValue::Int(value)) => Ok(F::from_f64(*value as f64)),
        Some(_) => Err(invalid_attribute(node, name)),
    }
}

/// A `Clip` bound: any non-NaN number, infinities included.
fn clip_bound<F: kernels::Float>(node: &Node, name: &str, default: F) -> Result<F, ExecutorError> {
    match node.attributes.get(name) {
        None => Ok(default),
        Some(AttributeValue::Float(value)) if !value.is_nan() => Ok(F::from_f64(*value)),
        Some(AttributeValue::Int(value)) => Ok(F::from_f64(*value as f64)),
        Some(_) => Err(invalid_attribute(node, name)),
    }
}

fn attribute_bool(node: &Node, name: &str, default: bool) -> Result<bool, ExecutorError> {
    match node.attributes.get(name) {
        Some(AttributeValue::Bool(value)) => Ok(*value),
        None => Ok(default),
        _ => Err(invalid_attribute(node, name)),
    }
}

fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
    let normalized = if axis < 0 { rank as i64 + axis } else { axis };
    (normalized >= 0 && normalized < rank as i64).then_some(normalized as usize)
}

fn normalize_axes(axes: &[i64], rank: usize) -> Option<Vec<usize>> {
    if axes.is_empty() {
        return None;
    }
    let mut normalized = axes
        .iter()
        .map(|axis| normalize_axis(*axis, rank))
        .collect::<Option<Vec<_>>>()?;
    normalized.sort_unstable();
    normalized.dedup();
    (normalized.len() == axes.len()).then_some(normalized)
}

/// Converts `value` elementwise to `target`, following C-style casts:
/// floats truncate toward zero (saturating, NaN to 0), non-zero values become
/// `true`, booleans become 0 or 1, and `int32` targets wrap to 32 bits.
// links: DES-NUM-004
// satisfies: REQ-NUM-008
fn cast(value: &TensorValue, target: &DType) -> TensorValue {
    let wrap = |values: Vec<i64>| {
        if *target == DType::Int32 {
            values
                .into_iter()
                .map(|value| value as i32 as i64)
                .collect()
        } else {
            values
        }
    };
    match (value, target) {
        (_, DType::Float32 | DType::BFloat16 | DType::Float16) => TensorValue::F32(value.to_f32()),
        (_, DType::Float64) => TensorValue::F64(value.to_f64()),
        (TensorValue::F32(values), DType::Bool) => {
            TensorValue::Bool(values.iter().map(|value| *value != 0.0).collect())
        }
        (TensorValue::F64(values), DType::Bool) => {
            TensorValue::Bool(values.iter().map(|value| *value != 0.0).collect())
        }
        (TensorValue::I64(values), DType::Bool) => {
            TensorValue::Bool(values.iter().map(|value| *value != 0).collect())
        }
        (TensorValue::Bool(values), DType::Bool) => TensorValue::Bool(values.clone()),
        (TensorValue::F32(values), _) => {
            TensorValue::I64(wrap(values.iter().map(|value| *value as i64).collect()))
        }
        (TensorValue::F64(values), _) => {
            TensorValue::I64(wrap(values.iter().map(|value| *value as i64).collect()))
        }
        (TensorValue::I64(values), _) => TensorValue::I64(wrap(values.clone())),
        (TensorValue::Bool(values), _) => {
            TensorValue::I64(values.iter().map(|value| i64::from(*value)).collect())
        }
    }
}

pub(super) fn unary_function<F: kernels::Float>(node: &Node) -> Option<fn(F) -> F> {
    Some(match &node.operation {
        Operation::GELU
            if matches!(
                node.attributes.get("approximate"),
                Some(AttributeValue::String(mode)) if mode == "none"
            ) =>
        {
            kernels::gelu_exact
        }
        Operation::Erf => kernels::erf,
        Operation::Log => kernels::log,
        Operation::ReLU => kernels::relu,
        Operation::Sigmoid => kernels::sigmoid,
        Operation::Tanh => kernels::tanh,
        Operation::Neg => kernels::neg,
        Operation::Exp => kernels::exp,
        Operation::Sqrt => kernels::sqrt,
        Operation::Abs => kernels::abs,
        Operation::Sin => kernels::sin,
        Operation::Cos => kernels::cos,
        Operation::GELU => kernels::gelu,
        Operation::SiLU => kernels::silu,
        _ => return None,
    })
}
