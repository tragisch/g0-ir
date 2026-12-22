//! Graph structure, tensor contracts and executable profile validation.
//!
//! [`validate_graph`] checks the graph's references, operations, types, shapes,
//! opset and state contracts. [`topological_order`] determines dependency order
//! and detects cycles. [`validate_graph_with_resolver`] also checks external
//! weight data. Use [`format_validation_error`] for diagnostics with graph context.
//! A valid IR graph may still exceed a backend's [`crate::Capabilities`].

mod state;
use state::*;
mod structure;
pub(crate) use structure::{
    is_packed_quantized_constant, validate_executable_f32_graph_with, validate_graph_and_order,
    validate_graph_in_order,
};
pub use structure::{
    topological_order, validate_executable_f32_graph, validate_graph, validate_graph_with_resolver,
};
mod elementwise;
use elementwise::*;
mod reduction;
use reduction::*;
mod shape;
use shape::*;
mod convolution;
use convolution::*;
mod normalization;
use normalization::*;
mod linear_algebra;
use linear_algebra::*;

use std::collections::VecDeque;
use std::fmt;

use crate::graph::{
    broadcast_shape, element_count, AttributeValue, Graph, NodeId, Operation, TensorData, ValueId,
};
use crate::types::WeightStorageDType;
use crate::types::{
    DType, LinearQuantization, Quantization, QuantizationGranularity, QuantizationScheme,
};
use crate::weights::WeightResolver;

/// Violation of a graph invariant, tensor contract or executable profile.
/// Use [`format_validation_error`] to add graph context to diagnostics.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ValidationError {
    InvalidGraphReference {
        field: &'static str,
        index: usize,
        id: usize,
    },
    UnknownInput {
        node: NodeId,
        value: ValueId,
    },
    UnknownOutput {
        node: NodeId,
        value: ValueId,
    },
    MissingProducer {
        value: ValueId,
    },
    UnsupportedOpsetVersion {
        version: u32,
    },
    Cycle,
    WrongInputCount {
        node: NodeId,
        expected: usize,
        actual: usize,
    },
    WrongOutputCount {
        node: NodeId,
        expected: usize,
        actual: usize,
    },
    DTypeMismatch {
        node: NodeId,
    },
    ShapeMismatch {
        node: NodeId,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    InvalidBroadcast {
        node: NodeId,
        left: Vec<usize>,
        right: Vec<usize>,
    },
    InvalidMatMul {
        node: NodeId,
        left: Vec<usize>,
        right: Vec<usize>,
    },
    InvalidReshape {
        node: NodeId,
        from: Vec<usize>,
        to: Vec<usize>,
    },
    MissingAttribute {
        node: NodeId,
        name: String,
    },
    InvalidAttribute {
        node: NodeId,
        name: String,
    },
    InvalidSoftmaxAxis {
        node: NodeId,
        axis: i64,
        rank: usize,
    },
    TensorSizeOverflow {
        value: ValueId,
    },
    InvalidConstantDataType {
        value: ValueId,
    },
    InvalidConstantDataLength {
        value: ValueId,
        expected: usize,
        actual: usize,
    },
    InvalidExternalPackageReference {
        value: ValueId,
    },
    InvalidExternalElementCount {
        value: ValueId,
        expected: usize,
        actual: usize,
    },
    InvalidExternalDataLength {
        value: ValueId,
        expected: u64,
        actual: u64,
    },
    InvalidExternalStorageDType {
        value: ValueId,
        storage_dtype: WeightStorageDType,
    },
    ExternalWeightResolution {
        value: ValueId,
        message: String,
    },
    NonFiniteConstantData {
        value: ValueId,
    },
    ConstantDataOnNonConstant {
        value: ValueId,
    },
    MissingConstantData {
        value: ValueId,
    },
    UnsupportedExecutableDType {
        value: ValueId,
    },
    UnsupportedExecutableQuantization {
        value: ValueId,
    },
    UnsupportedExecutableOperation {
        node: NodeId,
        operation: Operation,
    },
    UnsupportedExecutableSoftmaxAxis {
        node: NodeId,
    },
    ExecutableRequiresSingleOutput,
    QuantizedConstantDataUnsupported {
        value: ValueId,
    },
    InvalidQuantizationDType {
        value: ValueId,
        dtype: DType,
    },
    InvalidQuantizationScale {
        value: ValueId,
    },
    InvalidQuantizationAxis {
        value: ValueId,
        axis: usize,
        rank: usize,
    },
    InvalidQuantizationBlockSize {
        value: ValueId,
    },
    InvalidQuantizationParameterCount {
        value: ValueId,
        parameter: &'static str,
        expected: usize,
        actual: usize,
    },
    InvalidQuantizationZeroPoint {
        value: ValueId,
    },
    /// A recurrent state pair (`graph.state[pair]`) is malformed.
    InvalidState {
        pair: usize,
        reason: String,
    },
}

impl fmt::Display for ValidationError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidGraphReference { field, index, id } => {
                write!(f, "invalid ID {id} at {field}[{index}]")
            }
            Self::UnknownInput { node, value } => {
                write!(f, "node n{} references unknown input v{}", node.0, value.0)
            }
            Self::UnknownOutput { node, value } => {
                write!(f, "node n{} references unknown output v{}", node.0, value.0)
            }
            Self::UnsupportedOpsetVersion { version } => {
                write!(f, "unsupported G0-IR opset_version {version}")
            }
            Self::MissingProducer { value } => write!(f, "value v{} has no producer", value.0),
            Self::Cycle => f.write_str("graph contains a cycle"),
            Self::WrongInputCount {
                node,
                expected,
                actual,
            } => write!(
                f,
                "node n{} has {actual} inputs, expected {expected}",
                node.0
            ),
            Self::WrongOutputCount {
                node,
                expected,
                actual,
            } => write!(
                f,
                "node n{} has {actual} outputs, expected {expected}",
                node.0
            ),
            Self::DTypeMismatch { node } => write!(f, "node n{} has incompatible dtypes", node.0),
            Self::ShapeMismatch {
                node,
                expected,
                actual,
            } => write!(
                f,
                "node n{} has shape {:?}, expected {:?}",
                node.0, actual, expected
            ),
            Self::InvalidBroadcast { node, left, right } => write!(
                f,
                "node n{} cannot broadcast shapes {:?} and {:?}",
                node.0, left, right
            ),
            Self::InvalidMatMul { node, left, right } => write!(
                f,
                "node n{} cannot MatMul shapes {:?} and {:?}",
                node.0, left, right
            ),
            Self::InvalidReshape { node, from, to } => {
                write!(
                    f,
                    "node n{} cannot reshape {:?} into {:?}",
                    node.0, from, to
                )
            }
            Self::MissingAttribute { node, name } => {
                write!(f, "node n{} is missing attribute {name}", node.0)
            }
            Self::InvalidAttribute { node, name } => {
                write!(f, "node n{} has invalid attribute {name}", node.0)
            }
            Self::InvalidSoftmaxAxis { node, axis, rank } => write!(
                f,
                "node n{} has softmax axis {axis}, but rank is {rank}",
                node.0
            ),
            Self::InvalidConstantDataType { value } => {
                write!(
                    f,
                    "constant value v{} has data incompatible with its dtype",
                    value.0
                )
            }
            Self::InvalidConstantDataLength {
                value,
                expected,
                actual,
            } => write!(
                f,
                "constant value v{} has {actual} data elements, expected {expected}",
                value.0
            ),
            Self::InvalidExternalPackageReference { value } => {
                write!(f, "external data for value v{} has an empty package reference", value.0)
            }
            Self::InvalidExternalElementCount {
                value,
                expected,
                actual,
            } => write!(
                f,
                "external value v{} has {actual} elements, expected {expected}",
                value.0
            ),
            Self::InvalidExternalDataLength {
                value,
                expected,
                actual,
            } => write!(
                f,
                "external value v{} has {actual} bytes, expected {expected}",
                value.0
            ),
            Self::InvalidExternalStorageDType {
                value,
                storage_dtype,
            } => write!(
                f,
                "external value v{} has storage dtype {storage_dtype} incompatible with its tensor contract",
                value.0
            ),
            Self::ExternalWeightResolution { value, message } => write!(
                f,
                "cannot resolve external weight for value v{}: {message}",
                value.0
            ),
            Self::NonFiniteConstantData { value } => {
                write!(f, "constant value v{} has non-finite data", value.0)
            }
            Self::ConstantDataOnNonConstant { value } => {
                write!(
                    f,
                    "value v{} has data but is not produced by Constant",
                    value.0
                )
            }
            Self::MissingConstantData { value } => {
                write!(f, "constant value v{} has no inline data", value.0)
            }
            Self::UnsupportedExecutableDType { value } => write!(
                f,
                "value v{} has a dtype the executable profile cannot emit for its operation",
                value.0
            ),
            Self::UnsupportedExecutableQuantization { value } => write!(
                f,
                "value v{} is quantized and cannot be emitted by the executable f32 profile",
                value.0
            ),
            Self::UnsupportedExecutableOperation { node, operation } => write!(
                f,
                "node n{} uses {operation}, which is outside the executable f32 profile",
                node.0
            ),
            Self::UnsupportedExecutableSoftmaxAxis { node } => write!(
                f,
                "node n{} uses a Softmax axis outside the executable f32 profile",
                node.0
            ),
            Self::ExecutableRequiresSingleOutput => {
                f.write_str("the executable f32 profile requires at least one graph output")
            }
            Self::QuantizedConstantDataUnsupported { value } => write!(
                f,
                "quantized constant value v{} cannot carry inline data before packed weight support",
                value.0
            ),
            Self::InvalidQuantizationDType { value, dtype } => write!(
                f,
                "quantization on value v{} requires float16, bfloat16, or float32 logical dtype, got {dtype}",
                value.0
            ),
            Self::InvalidQuantizationScale { value } => write!(
                f,
                "quantization scales for value v{} must be finite and positive",
                value.0
            ),
            Self::InvalidQuantizationAxis { value, axis, rank } => write!(
                f,
                "quantization axis {axis} for value v{} is outside rank {rank}",
                value.0
            ),
            Self::InvalidQuantizationBlockSize { value } => write!(
                f,
                "quantization block size for value v{} must be greater than zero",
                value.0
            ),
            Self::InvalidQuantizationParameterCount {
                value,
                parameter,
                expected,
                actual,
            } => write!(
                f,
                "quantization {parameter} for value v{} has {actual} values, expected {expected}",
                value.0
            ),
            Self::InvalidQuantizationZeroPoint { value } => write!(
                f,
                "quantization zero points for value v{} are incompatible with its scheme or storage dtype",
                value.0
            ),
            Self::TensorSizeOverflow { value } => write!(f, "tensor storage size overflow for value v{}", value.0),
            Self::InvalidState { pair, reason } => write!(f, "state pair {pair}: {reason}"),
        }
    }
}

impl std::error::Error for ValidationError {}

// links: DES-VAL-003
// satisfies: REQ-VAL-007
pub fn format_validation_error(graph: &Graph, error: &ValidationError) -> String {
    let Some(node_id) = error_node(error) else {
        return match error {
            ValidationError::MissingProducer { value } => {
                format!("{error}; value={}", value_label(graph, *value))
            }
            ValidationError::UnsupportedOpsetVersion { version } => {
                format!("{error}; version={version}")
            }
            _ => error.to_string(),
        };
    };

    let Some(node) = graph.nodes.get(node_id.0) else {
        return error.to_string();
    };

    let name = node.name.as_deref().unwrap_or("<unnamed>");
    let mut message = format!("node n{} `{name}` {}: {error}", node.id.0, node.operation);
    if !node.inputs.is_empty() {
        message.push_str("; inputs=[");
        write_value_list(graph, &node.inputs, &mut message);
        message.push(']');
    }
    if !node.outputs.is_empty() {
        message.push_str("; outputs=[");
        write_value_list(graph, &node.outputs, &mut message);
        message.push(']');
    }
    message
}

fn error_node(error: &ValidationError) -> Option<NodeId> {
    match error {
        ValidationError::UnknownInput { node, .. }
        | ValidationError::UnknownOutput { node, .. }
        | ValidationError::WrongInputCount { node, .. }
        | ValidationError::WrongOutputCount { node, .. }
        | ValidationError::DTypeMismatch { node }
        | ValidationError::ShapeMismatch { node, .. }
        | ValidationError::InvalidBroadcast { node, .. }
        | ValidationError::InvalidMatMul { node, .. }
        | ValidationError::InvalidReshape { node, .. }
        | ValidationError::MissingAttribute { node, .. }
        | ValidationError::InvalidAttribute { node, .. }
        | ValidationError::InvalidSoftmaxAxis { node, .. }
        | ValidationError::UnsupportedExecutableOperation { node, .. }
        | ValidationError::UnsupportedExecutableSoftmaxAxis { node } => Some(*node),
        ValidationError::InvalidGraphReference { .. }
        | ValidationError::MissingProducer { .. }
        | ValidationError::UnsupportedOpsetVersion { .. }
        | ValidationError::Cycle
        | ValidationError::TensorSizeOverflow { .. }
        | ValidationError::InvalidConstantDataType { .. }
        | ValidationError::InvalidConstantDataLength { .. }
        | ValidationError::InvalidExternalPackageReference { .. }
        | ValidationError::InvalidExternalElementCount { .. }
        | ValidationError::InvalidExternalDataLength { .. }
        | ValidationError::InvalidExternalStorageDType { .. }
        | ValidationError::ExternalWeightResolution { .. }
        | ValidationError::NonFiniteConstantData { .. }
        | ValidationError::ConstantDataOnNonConstant { .. }
        | ValidationError::MissingConstantData { .. }
        | ValidationError::UnsupportedExecutableDType { .. }
        | ValidationError::UnsupportedExecutableQuantization { .. }
        | ValidationError::ExecutableRequiresSingleOutput
        | ValidationError::QuantizedConstantDataUnsupported { .. }
        | ValidationError::InvalidQuantizationDType { .. }
        | ValidationError::InvalidQuantizationScale { .. }
        | ValidationError::InvalidQuantizationAxis { .. }
        | ValidationError::InvalidQuantizationBlockSize { .. }
        | ValidationError::InvalidQuantizationParameterCount { .. }
        | ValidationError::InvalidQuantizationZeroPoint { .. }
        | ValidationError::InvalidState { .. } => None,
    }
}

fn write_value_list(graph: &Graph, values: &[ValueId], output: &mut String) {
    for (index, value) in values.iter().enumerate() {
        if index > 0 {
            output.push_str(", ");
        }
        output.push_str(&value_label(graph, *value));
    }
}

fn value_label(graph: &Graph, value: ValueId) -> String {
    match graph.values.get(value.0) {
        Some(value_ref) => match value_ref.name.as_deref() {
            Some(name) => format!("v{} `{name}`", value.0),
            None => format!("v{}", value.0),
        },
        None => format!("v{} <unknown>", value.0),
    }
}

fn required_ints<'a>(
    graph: &'a Graph,
    node: NodeId,
    name: &str,
) -> Result<&'a [i64], ValidationError> {
    match graph.nodes[node.0].attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Ok(values),
        Some(_) => Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        }),
        None => Err(ValidationError::MissingAttribute {
            node,
            name: name.to_string(),
        }),
    }
}

fn optional_ints(
    graph: &Graph,
    node: NodeId,
    name: &str,
) -> Result<Option<Vec<i64>>, ValidationError> {
    match graph.nodes[node.0].attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Ok(Some(values.clone())),
        Some(_) => Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        }),
        None => Ok(None),
    }
}

fn required_int(graph: &Graph, node: NodeId, name: &str) -> Result<i64, ValidationError> {
    match graph.nodes[node.0].attributes.get(name) {
        Some(AttributeValue::Int(value)) => Ok(*value),
        Some(_) => Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        }),
        None => Err(ValidationError::MissingAttribute {
            node,
            name: name.to_string(),
        }),
    }
}

fn optional_bool(
    graph: &Graph,
    node: NodeId,
    name: &str,
    default: bool,
) -> Result<bool, ValidationError> {
    match graph.nodes[node.0].attributes.get(name) {
        Some(AttributeValue::Bool(value)) => Ok(*value),
        Some(_) => Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        }),
        None => Ok(default),
    }
}

fn optional_float(
    graph: &Graph,
    node: NodeId,
    name: &str,
    default: f64,
) -> Result<f64, ValidationError> {
    match graph.nodes[node.0].attributes.get(name) {
        Some(AttributeValue::Float(value)) if value.is_finite() => Ok(*value),
        Some(AttributeValue::Int(value)) => Ok(*value as f64),
        Some(_) => Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        }),
        None => Ok(default),
    }
}

fn optional_int(
    graph: &Graph,
    node: NodeId,
    name: &str,
    default: usize,
) -> Result<usize, ValidationError> {
    match graph.nodes[node.0].attributes.get(name) {
        Some(AttributeValue::Int(value)) => {
            usize::try_from(*value).map_err(|_| ValidationError::InvalidAttribute {
                node,
                name: name.to_string(),
            })
        }
        Some(_) => Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        }),
        None => Ok(default),
    }
}

fn ints_as_fixed_array<const N: usize>(
    graph: &Graph,
    node: NodeId,
    name: &str,
    default: [usize; N],
) -> Result<[usize; N], ValidationError> {
    let Some(value) = graph.nodes[node.0].attributes.get(name) else {
        return Ok(default);
    };
    let AttributeValue::Ints(values) = value else {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        });
    };
    if values.len() != N {
        return Err(ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        });
    }
    let mut output = [0; N];
    for (index, value) in values.iter().enumerate() {
        output[index] = usize::try_from(*value).map_err(|_| ValidationError::InvalidAttribute {
            node,
            name: name.to_string(),
        })?;
    }
    Ok(output)
}

fn ints_as_shape(values: &[i64], node: NodeId, name: &str) -> Result<Vec<usize>, ValidationError> {
    values
        .iter()
        .map(|value| {
            usize::try_from(*value).map_err(|_| ValidationError::InvalidAttribute {
                node,
                name: name.to_string(),
            })
        })
        .collect()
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

fn expect_inputs(graph: &Graph, node: NodeId) -> Result<(), ValidationError> {
    let actual = graph.nodes[node.0].inputs.len();
    let range = graph.nodes[node.0].operation.contract().inputs;
    let expected = *range.start();
    if range.contains(&actual) {
        Ok(())
    } else {
        Err(ValidationError::WrongInputCount {
            node,
            expected,
            actual,
        })
    }
}

fn expect_outputs(graph: &Graph, node: NodeId, expected: usize) -> Result<(), ValidationError> {
    let actual = graph.nodes[node.0].outputs.len();
    if actual == expected {
        Ok(())
    } else {
        Err(ValidationError::WrongOutputCount {
            node,
            expected,
            actual,
        })
    }
}

fn expect_shape(
    node: NodeId,
    expected: Vec<usize>,
    actual: &[usize],
) -> Result<(), ValidationError> {
    if actual == expected {
        Ok(())
    } else {
        Err(ValidationError::ShapeMismatch {
            node,
            expected,
            actual: actual.to_vec(),
        })
    }
}
