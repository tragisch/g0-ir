//! Reference execution of static graphs with typed tensors and explicit recurrent state.
//!
//! [`ReferenceExecutor::new`] validates and prepares a graph for repeated execution.
//! Use [`ReferenceExecutor::execute`] for named `f32` inputs, or
//! [`ReferenceExecutor::execute_typed_outputs`] for multiple typed outputs.
//! [`TensorValue`] stores flattened row-major data; shapes come from the graph.
//! External constants require [`ReferenceExecutor::new_with_resolver`].
//! For recurrent graphs create an [`ExecutorState`] with
//! [`ReferenceExecutor::initial_state`] and advance it with
//! [`ReferenceExecutor::execute_step`].
//!
//! # Example
//!
//! ```rust
//! use g0_ir::{DType, Graph, ReferenceExecutor, TensorType, TensorValue};
//!
//! let mut graph = Graph::new("double");
//! let x = graph.input("x", TensorType::new(DType::Int64, [2]))?;
//! let y = graph.add("y", x, x)?;
//! graph.set_output(y)?;
//! let executor = ReferenceExecutor::new(graph)?;
//! let output = executor.execute_typed(&[("x", TensorValue::I64(vec![3, -2]))])?;
//! assert_eq!(output, TensorValue::I64(vec![6, -4]));
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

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

/// Reference executor for validated G0-IR graphs.
///
/// It caches a topological execution order and tensor lifetimes. Runtime tensors
/// use [`TensorValue`] with floating-point, integer and boolean storage.
/// External constants require a [`WeightResolver`]; recurrent state is passed
/// separately through [`ExecutorState`].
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

pub(crate) mod dynamic;
mod evaluation;
mod executor;
mod memory;
mod plan;
pub(crate) mod region;
mod scan;
mod state;
mod value;

pub use dynamic::{
    DimensionBounds, RuntimeDimension, RuntimeGraph, RuntimeSession, RuntimeShapeError,
    RuntimeTensor,
};
pub(crate) use evaluation::evaluate_node;
pub(crate) use memory::{
    quant_granularity, quantization_zero_points, quantized_bits, quantized_signed,
};
pub use region::{
    Region, RegionCounts, RegionPort, RegionProgram, RegionSession, RegionStep, RegionType,
};
pub use scan::{ScanModel, ScanSession};
pub use state::ExecutorState;
pub use value::TensorValue;
