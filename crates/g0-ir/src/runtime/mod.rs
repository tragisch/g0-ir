use std::collections::VecDeque;
use std::fmt;
use std::sync::Arc;

use crate::graph::{
    element_count, AttributeValue, Graph, Node, NodeId, Operation, TensorData, ValueId,
};
use crate::halfprec;
use crate::kernels;
use crate::types::{DType, WeightStorageDType};
use crate::validation::ValidationError;
use crate::weights::WeightResolver;

/// Single-threaded, stateless reference executor for G0-IR graphs.
///
/// The executor validates a graph when it is constructed, computes and caches a
/// topological order, and keeps intermediate tensors in typed flat row-major
/// buffers ([`TensorValue`]). It supports every Opset 1 and Opset 2 operation:
/// arithmetic and neural-network operations on `float32` (`Add`, `Sub`, and
/// `Mul` also on integers), and data-movement operations (`Reshape`,
/// `Transpose`, `Concat`, `Gather`, `Slice`, `Expand`, `Squeeze`, `Unsqueeze`,
/// `Pad`, `Where`) on `float32`, `int32`, `int64`, and `bool`. External FP32
/// constants are resolved through an explicit [`WeightResolver`].
#[derive(Clone)]
pub struct ReferenceExecutor {
    graph: Graph,
    topological_order: Vec<NodeId>,
    lifetimes: Vec<crate::TensorLifetime>,
    resolver: Option<Arc<dyn WeightResolver>>,
}

/// Errors raised while constructing or executing a reference graph.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum ExecutorError {
    Validation(ValidationError),
    UnsupportedOperation {
        node: NodeId,
        operation: Operation,
    },
    UnsupportedDType {
        value: ValueId,
        dtype: DType,
    },
    UnsupportedQuantization {
        value: ValueId,
    },
    RequiresSingleOutput,
    MissingConstantData {
        value: ValueId,
    },
    ExternalResolverRequired {
        value: ValueId,
    },
    ExternalWeightResolution {
        value: ValueId,
        message: String,
    },
    InvalidExternalData {
        value: ValueId,
        message: String,
    },
    InputCountMismatch {
        expected: usize,
        actual: usize,
    },
    UnknownInput {
        name: String,
    },
    MissingInput {
        value: ValueId,
        name: Option<String>,
    },
    InputLengthMismatch {
        value: ValueId,
        expected: usize,
        actual: usize,
    },
    MissingRuntimeValue {
        value: ValueId,
    },
    InvalidAttribute {
        node: NodeId,
        name: String,
    },
    ExecutionShapeMismatch {
        node: NodeId,
        expected: Vec<usize>,
        actual: Vec<usize>,
    },
    InvalidReduction {
        node: NodeId,
        operation: Operation,
        message: String,
    },
    InvalidIndices {
        node: NodeId,
        message: String,
    },
    InputDTypeMismatch {
        value: ValueId,
        expected: DType,
    },
    /// An [`ExecutorState`] does not fit the state pairs of the executor's
    /// graph: it must hold `depth` tensors per pair. `expected` and `actual`
    /// count tensors over all pairs.
    StateMismatch {
        expected: usize,
        actual: usize,
    },
}

impl fmt::Display for ExecutorError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(error) => write!(f, "{error}"),
            Self::StateMismatch { expected, actual } => write!(
                f,
                "state holds {actual} tensors, but the graph's state pairs need {expected}"
            ),
            Self::UnsupportedOperation { node, operation } => {
                write!(
                    f,
                    "reference executor does not support {operation} at node n{}",
                    node.0
                )
            }
            Self::UnsupportedDType { value, dtype } => write!(
                f,
                "reference executor does not support {dtype} at value v{}",
                value.0
            ),
            Self::UnsupportedQuantization { value } => write!(
                f,
                "reference executor does not support quantization at value v{}",
                value.0
            ),
            Self::RequiresSingleOutput => {
                f.write_str("reference executor requires exactly one graph output")
            }
            Self::MissingConstantData { value } => {
                write!(f, "constant value v{} has no executable data", value.0)
            }
            Self::ExternalResolverRequired { value } => write!(
                f,
                "external constant value v{} requires a weight resolver",
                value.0
            ),
            Self::ExternalWeightResolution { value, message } => write!(
                f,
                "cannot resolve external constant v{}: {message}",
                value.0
            ),
            Self::InvalidExternalData { value, message } => {
                write!(f, "invalid external data for value v{}: {message}", value.0)
            }
            Self::InputCountMismatch { expected, actual } => write!(
                f,
                "reference executor expected {expected} inputs, got {actual}"
            ),
            Self::UnknownInput { name } => write!(f, "graph has no input named `{name}`"),
            Self::MissingInput { value, name } => match name {
                Some(name) => write!(f, "missing input `{name}` (value v{})", value.0),
                None => write!(f, "missing input value v{}", value.0),
            },
            Self::InputLengthMismatch {
                value,
                expected,
                actual,
            } => write!(
                f,
                "input value v{} has {actual} elements, expected {expected}",
                value.0
            ),
            Self::MissingRuntimeValue { value } => {
                write!(f, "runtime value v{} was not produced", value.0)
            }
            Self::InvalidAttribute { node, name } => {
                write!(f, "node n{} has invalid runtime attribute {name}", node.0)
            }
            Self::ExecutionShapeMismatch {
                node,
                expected,
                actual,
            } => write!(
                f,
                "node n{} produced shape {:?}, expected {:?}",
                node.0, actual, expected
            ),
            Self::InvalidReduction {
                node,
                operation,
                message,
            } => write!(
                f,
                "cannot execute {operation} at node n{}: {message}",
                node.0
            ),
            Self::InvalidIndices { node, message } => {
                write!(f, "invalid indices at node n{}: {message}", node.0)
            }
            Self::InputDTypeMismatch { value, expected } => write!(
                f,
                "input value v{} does not match its {expected} contract",
                value.0
            ),
        }
    }
}

impl std::error::Error for ExecutorError {}

impl From<ValidationError> for ExecutorError {
    fn from(error: ValidationError) -> Self {
        Self::Validation(error)
    }
}

mod evaluation;
mod executor;
mod memory;
mod plan;
mod state;
mod value;

pub(crate) use evaluation::evaluate_node;
pub(crate) use memory::{
    quant_granularity, quantization_zero_points, quantized_bits, quantized_signed,
};
pub use state::ExecutorState;
pub use value::TensorValue;
