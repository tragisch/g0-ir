//! Construction and inspection of static, typed computation graphs.
//!
//! A [`Graph`] contains [`Node`]s (operations) and [`Value`]s (tensor edges).
//! [`ValueId`] and [`NodeId`] identify entries within that graph. Start with
//! [`Graph::new`] and [`Graph::input`]; operation builders infer output types
//! and update the required opset. [`Graph::validate`]
//! checks the complete graph, including direct edits to its public tables.
//! Use [`TensorData`] for constants and [`StatePair`] for recurrence across steps.
//!
//! # Example
//!
//! ```rust
//! use g0_ir::{DType, Graph, TensorType};
//!
//! let mut graph = Graph::new("bias");
//! let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
//! let bias = graph.constant_f32("bias", TensorType::new(DType::Float32, [2]), [1.0, 2.0])?;
//! let y = graph.add("y", x, bias)?;
//! graph.set_output(y)?;
//! graph.validate()?;
//! assert_eq!(graph.values[y.0].tensor.shape, [2]);
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```
//!
//! See [`crate::runtime`] to execute a graph and [`crate::serialization`] to exchange it.

use std::collections::BTreeMap;
use std::fmt;

use crate::types::{TensorType, WeightStorageDType};
use crate::validation::{validate_graph, ValidationError};
use crate::weights::WeightResolver;

/// Index into [`Graph::values`], local to a single graph.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct ValueId(pub usize);

/// Index into [`Graph::nodes`], local to a single graph.
#[derive(Clone, Copy, Debug, Eq, Ord, PartialEq, PartialOrd)]
pub struct NodeId(pub usize);

mod attributes;
mod builder;
mod operation;
mod operators;
mod shape;

pub use attributes::AttributeValue;
pub use operation::Operation;
pub(crate) use shape::{
    broadcast_shape, checked_element_count, convolution_output_dim, element_count, range_integer,
    range_length, range_length_i64, slice_length,
};

/// Tensor data for constant values.
///
/// New storage forms are added in minor releases, so code outside this crate
/// must keep a wildcard arm when it matches on one.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum TensorData {
    Float32(Vec<f32>),
    /// Inline data for `float64` constants.
    Float64(Vec<f64>),
    /// Inline integer data for `int64` and `int32` constants.
    Int64(Vec<i64>),
    /// Inline data for `bool` constants.
    Bool(Vec<bool>),
    External(ExternalTensorData),
}

/// A reference to a byte range in a G0-IR weight package.
#[derive(Clone, Debug, PartialEq)]
pub struct ExternalTensorData {
    pub package: String,
    pub offset: u64,
    pub byte_length: u64,
    pub element_count: usize,
    pub storage_dtype: WeightStorageDType,
}

impl TensorData {
    pub fn len(&self) -> usize {
        match self {
            Self::Float32(values) => values.len(),
            Self::Float64(values) => values.len(),
            Self::Int64(values) => values.len(),
            Self::Bool(values) => values.len(),
            Self::External(reference) => reference.element_count,
        }
    }

    /// Returns whether the tensor contains zero elements.
    pub fn is_empty(&self) -> bool {
        self.len() == 0
    }

    pub fn as_f32(&self) -> &[f32] {
        match self {
            Self::Float32(values) => values,
            Self::Float64(_) | Self::Int64(_) | Self::Bool(_) => {
                panic!("tensor data is not float32")
            }
            Self::External(_) => panic!("external tensor data must be resolved first"),
        }
    }
}

/// Typed tensor edge with an optional producer and constant payload.
#[derive(Clone, Debug, PartialEq)]
pub struct Value {
    pub id: ValueId,
    pub name: Option<String>,
    pub tensor: TensorType,
    pub producer: Option<NodeId>,
    pub data: Option<TensorData>,
}

/// Operation with ordered input and output ports. Repeated inputs are significant.
#[derive(Clone, Debug, PartialEq)]
pub struct Node {
    pub id: NodeId,
    pub name: Option<String>,
    pub operation: Operation,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub attributes: BTreeMap<String, AttributeValue>,
    pub metadata: BTreeMap<String, String>,
}

/// Static computation with ordered inputs, outputs and optional recurrent state.
/// Call [`Graph::validate`] after editing the public tables directly.
#[derive(Clone, Debug, PartialEq)]
pub struct Graph {
    pub name: String,
    pub opset_version: u32,
    pub values: Vec<Value>,
    pub nodes: Vec<Node>,
    pub inputs: Vec<ValueId>,
    pub outputs: Vec<ValueId>,
    pub metadata: BTreeMap<String, String>,
    /// Recurrent state: each pair says that graph output `output` is the next
    /// value of graph input `input`. Empty for stateless graphs.
    pub state: Vec<StatePair>,
}

/// One recurrent state slot of a [`Graph`]: positions into `graph.inputs`
/// and `graph.outputs`. The graph itself stays acyclic; a stateful runner
/// feeds output `output` of one step back as input `input` of a later step.
///
/// `depth` is the delay in steps: input `input` of step `t` is output
/// `output` of step `t - depth`, and zeros for the first `depth` steps. With
/// the default depth `1` that is the output of the previous step. A runner
/// keeps the last `depth` outputs of the pair (a delay line); the graph still
/// has a single input for the pair. Build pairs with [`StatePair::new`] or
/// [`Graph::add_state`].
#[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
#[non_exhaustive]
pub struct StatePair {
    /// Position in `graph.inputs`.
    pub input: usize,
    /// Position in `graph.outputs`.
    pub output: usize,
    /// Delay in steps, at least `1` (validated).
    pub depth: usize,
}

impl StatePair {
    /// A pair with depth `1`: input `input` of a step is output `output` of
    /// the previous step.
    pub fn new(input: usize, output: usize) -> Self {
        Self {
            input,
            output,
            depth: 1,
        }
    }

    /// The same pair with delay `depth` (see [`StatePair`]).
    pub fn with_depth(mut self, depth: usize) -> Self {
        self.depth = depth;
        self
    }
}

/// Failure to build an operation or look up a value in a graph.
#[derive(Clone, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum GraphError {
    UnknownValue(ValueId),
    InvalidMatMulShape {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    InvalidReshape {
        from: Vec<usize>,
        to: Vec<usize>,
    },
    InvalidBroadcast {
        left: Vec<usize>,
        right: Vec<usize>,
    },
    InvalidTransposePermutation {
        rank: usize,
        perm: Vec<usize>,
    },
    InvalidConstantData {
        expected: usize,
        actual: usize,
    },
    InvalidAttribute {
        operation: Operation,
        name: String,
    },
    InvalidOperationShape {
        operation: Operation,
        reason: String,
    },
    Validation(ValidationError),
}

impl fmt::Display for GraphError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownValue(id) => write!(f, "unknown value v{}", id.0),
            Self::InvalidMatMulShape { left, right } => {
                write!(f, "invalid MatMul shapes {:?} and {:?}", left, right)
            }
            Self::InvalidReshape { from, to } => {
                write!(f, "cannot reshape {:?} into {:?}", from, to)
            }
            Self::InvalidBroadcast { left, right } => {
                write!(f, "cannot broadcast shapes {:?} and {:?}", left, right)
            }
            Self::InvalidTransposePermutation { rank, perm } => {
                write!(
                    f,
                    "invalid transpose permutation {:?} for rank {}",
                    perm, rank
                )
            }
            Self::InvalidConstantData { expected, actual } => {
                write!(f, "constant data has {actual} values, expected {expected}")
            }
            Self::InvalidAttribute { operation, name } => {
                write!(f, "invalid {operation} attribute {name}")
            }
            Self::InvalidOperationShape { operation, reason } => {
                write!(f, "invalid {operation} shape: {reason}")
            }
            Self::Validation(error) => write!(f, "{error}"),
        }
    }
}

impl std::error::Error for GraphError {}

impl From<ValidationError> for GraphError {
    fn from(value: ValidationError) -> Self {
        Self::Validation(value)
    }
}
