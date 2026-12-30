//! Backend integration, capability checks and execution planning.
//!
//! A [`Backend`] declares its [`Capabilities`] and turns a graph into
//! [`BackendOutput`]. [`prepare`] validates and optimizes the graph, checks
//! the target's profile and builds an [`ExecutionPlan`] with topological order
//! and a [`MemoryPlan`]. [`prepare_unoptimized`] skips optimization. A backend
//! may also impose rules beyond its capability profile during emission.
//! The built-in [`rust`] backend emits standalone Rust source. External backends
//! can use [`crate::plugin::serve`].
//!
//! # Example
//!
//! ```rust
//! use g0_ir::{DType, Graph, TensorType};
//! use g0_ir::backends::{prepare, rust};
//!
//! let mut graph = Graph::new("relu");
//! let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
//! let y = graph.relu("y", x)?;
//! graph.set_output(y)?;
//! let plan = prepare(&graph, &rust::capabilities())?;
//! assert_eq!(plan.execution_order().len(), plan.graph().nodes.len());
//! # Ok::<(), Box<dyn std::error::Error>>(())
//! ```

use std::borrow::Cow;
use std::fmt;
use std::path::{Path, PathBuf};

use crate::graph::{Graph, NodeId, Operation, TensorData, ValueId};
use crate::optimizer::{optimize, OptimizeError};
use crate::types::{DType, WeightStorageDType};
use crate::validation::{topological_order, ValidationError};
use crate::weights::WeightResolver;

pub mod capabilities;
pub(crate) mod memory;
pub use memory::{MemoryPlan, TensorAllocation, TensorLifetime};
/// Built-in Rust backend with validation and weight resolution.
pub mod rust;

pub use capabilities::{
    Capabilities, OperationLimits, ProfileError, ProfileRule, KNOWN_OPSET_VERSIONS,
};

/// A code generator or runtime adapter for G0-IR graphs.
///
/// `emit` receives a graph as parsed, not yet validated or optimized: each
/// backend validates and picks its own optimization passes. A backend should
/// reject every graph that [`Backend::capabilities`] rejects, so callers can
/// check a graph without running the backend.
pub trait Backend {
    /// Command name, for example `coreai` in `g0-ir coreai graph.json`.
    /// Lowercase ASCII letters, digits, `_` and `-`.
    fn name(&self) -> &str;

    /// One line for `g0-ir help`.
    fn description(&self) -> &str;

    /// The graphs this backend accepts.
    fn capabilities(&self) -> Capabilities;

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError>;

    /// Emit a runtime version 1 model. [`crate::plugin::serve`] calls it only
    /// if [`Backend::capabilities`] advertises runtime version 1, after the
    /// operations and dtypes of the model passed
    /// [`Capabilities::check_runtime`]. `document` is the envelope as
    /// received. Shape-dependent rules are left to the backend.
    fn emit_runtime(
        &self,
        model: &crate::RuntimeGraph,
        document: &str,
        options: &EmitOptions,
    ) -> Result<BackendOutput, BackendError> {
        let _ = (model, document, options);
        Err(BackendError::Other {
            backend: self.name().to_string().into(),
            message: "runtime_version 1 is unsupported".into(),
        })
    }

    /// Emit a runtime version 2 Scan program. [`crate::plugin::serve`] calls
    /// it only if [`Backend::capabilities`] advertises runtime version 2,
    /// after the body passed [`Capabilities::check`]. `document` is the
    /// program as received.
    fn emit_scan(
        &self,
        model: &crate::ScanModel,
        document: &str,
        options: &EmitOptions,
    ) -> Result<BackendOutput, BackendError> {
        let _ = (model, document, options);
        Err(BackendError::Other {
            backend: self.name().to_string().into(),
            message: "runtime_version 2 is unsupported".into(),
        })
    }
}

/// Optimized graph and stable topological node order checked against a
/// backend's [`Capabilities`] profile.
#[derive(Clone, Debug, PartialEq)]
pub struct ExecutionPlan {
    graph: Graph,
    execution_order: Vec<NodeId>,
    memory: MemoryPlan,
}

impl ExecutionPlan {
    pub fn memory_plan(&self) -> &MemoryPlan {
        &self.memory
    }

    pub fn graph(&self) -> &Graph {
        &self.graph
    }

    pub fn execution_order(&self) -> &[NodeId] {
        &self.execution_order
    }

    pub fn into_graph(self) -> Graph {
        self.graph
    }
}

/// Validates, optimizes, and capability-checks `graph` against `capabilities`,
/// returning an [`ExecutionPlan`] with a topological execution order.
// links: DES-MEM-001
// satisfies: REQ-MEM-010
// links: DES-CAP-002
// satisfies: REQ-CAP-008
pub fn prepare(graph: &Graph, capabilities: &Capabilities) -> Result<ExecutionPlan, BackendError> {
    memory::check_sizes(graph)?;
    graph.validate().map_err(BackendError::from)?;
    let optimized = optimize(graph).map_err(BackendError::from)?;
    plan(optimized, capabilities)
}

/// Like [`prepare`], without the optimization passes (`--no-optimize`).
// links: DES-CAP-002
// satisfies: REQ-CAP-008
pub fn prepare_unoptimized(
    graph: &Graph,
    capabilities: &Capabilities,
) -> Result<ExecutionPlan, BackendError> {
    memory::check_sizes(graph)?;
    graph.validate().map_err(BackendError::from)?;
    plan(graph.clone(), capabilities)
}

// links: DES-CAP-002
// satisfies: REQ-CAP-008
fn plan(graph: Graph, capabilities: &Capabilities) -> Result<ExecutionPlan, BackendError> {
    capabilities.check_validated(&graph)?;
    let execution_order = topological_order(&graph)?;
    Ok(ExecutionPlan {
        memory: MemoryPlan::new(&graph, &execution_order)?,
        graph,
        execution_order,
    })
}

/// Options the caller passes to [`Backend::emit`].
#[derive(Clone, Debug, Default, PartialEq)]
#[non_exhaustive]
pub struct EmitOptions {
    /// Directory to resolve relative external weight packages against
    /// (`--weights <dir>`).
    pub weights_dir: Option<PathBuf>,
    /// Backend-specific arguments (everything after `--` on the command line).
    pub args: Vec<String>,
    /// Skip G0-IR's optimization passes (`--no-optimize`): the backend
    /// validates, checks and emits the graph as given.
    pub no_optimize: bool,
}

impl EmitOptions {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_weights_dir(mut self, directory: impl Into<PathBuf>) -> Self {
        self.weights_dir = Some(directory.into());
        self
    }

    pub fn with_args(mut self, args: impl IntoIterator<Item = String>) -> Self {
        self.args = args.into_iter().collect();
        self
    }

    pub fn with_no_optimize(mut self, no_optimize: bool) -> Self {
        self.no_optimize = no_optimize;
        self
    }
}

/// What a backend produces.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum BackendOutput {
    /// One text document, written to standard output by the CLI.
    Text(String),
    /// Several files, written below the directory given with `--out <dir>`.
    Files(Vec<OutputFile>),
}

/// One generated file. `path` is relative and stays inside the output
/// directory (no `..`, no root).
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub struct OutputFile {
    pub path: PathBuf,
    pub contents: Vec<u8>,
}

impl OutputFile {
    pub fn new(path: impl Into<PathBuf>, contents: impl Into<Vec<u8>>) -> Self {
        Self {
            path: path.into(),
            contents: contents.into(),
        }
    }

    /// True if `path` is relative and has only normal components.
    pub fn has_safe_path(&self) -> bool {
        is_safe_relative_path(&self.path)
    }
}

// links: DES-PLG-003
// satisfies: REQ-PLG-006
pub(crate) fn is_safe_relative_path(path: &Path) -> bool {
    !path.as_os_str().is_empty()
        && path
            .components()
            .all(|component| matches!(component, std::path::Component::Normal(_)))
}

/// Fails if `options` carries backend-specific arguments; for backends that
/// take none.
pub fn reject_args(backend: &'static str, options: &EmitOptions) -> Result<(), BackendError> {
    match options.args.first() {
        None => Ok(()),
        Some(argument) => Err(BackendError::Other {
            backend: backend.into(),
            message: format!("unexpected argument `{argument}`"),
        }),
    }
}

/// The built-in reference backend (`rust`).
pub fn builtin() -> [&'static dyn Backend; 1] {
    [&rust::RustBackend]
}

/// A backend capability error after G0-IR's structural validation succeeded.
#[derive(Clone, Debug, PartialEq)]
#[non_exhaustive]
pub enum BackendError {
    Validation(ValidationError),
    Optimization(OptimizeError),
    UnsupportedOpsetVersion {
        backend: Cow<'static, str>,
        version: u32,
    },
    RequiresSingleOutput {
        backend: Cow<'static, str>,
    },
    UnsupportedOperation {
        backend: Cow<'static, str>,
        node: NodeId,
        operation: Operation,
    },
    UnsupportedDType {
        backend: Cow<'static, str>,
        value: ValueId,
        dtype: DType,
    },
    UnsupportedQuantization {
        backend: Cow<'static, str>,
        value: ValueId,
    },
    UnsupportedExternalWeights {
        backend: Cow<'static, str>,
        value: ValueId,
    },
    MissingConstantData {
        backend: Cow<'static, str>,
        value: ValueId,
    },
    UnsupportedSoftmaxAxis {
        backend: Cow<'static, str>,
        node: NodeId,
    },
    /// A node breaks an attribute limit or rule of the backend's capability profile.
    ProfileViolation {
        backend: Cow<'static, str>,
        node: NodeId,
        reason: String,
    },
    ExternalWeightResolution {
        backend: Cow<'static, str>,
        value: ValueId,
        message: String,
    },
    /// Any other failure, for backends whose errors fit no variant above.
    Other {
        backend: Cow<'static, str>,
        message: String,
    },
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Validation(error) => write!(f, "{error}"),
            Self::Optimization(error) => write!(f, "backend optimization failed: {error}"),
            Self::UnsupportedOpsetVersion { backend, version } => {
                write!(
                    f,
                    "{backend} backend does not support opset_version {version}"
                )
            }
            Self::RequiresSingleOutput { backend } => {
                write!(f, "{backend} backend requires exactly one graph output")
            }
            Self::UnsupportedOperation {
                backend,
                node,
                operation,
            } => write!(
                f,
                "{backend} backend does not support {operation} at node n{}",
                node.0
            ),
            Self::UnsupportedDType {
                backend,
                value,
                dtype,
            } => write!(
                f,
                "{backend} backend does not support {dtype} at value v{}",
                value.0
            ),
            Self::UnsupportedQuantization { backend, value } => write!(
                f,
                "{backend} backend does not support quantization at value v{}",
                value.0
            ),
            Self::UnsupportedExternalWeights { backend, value } => write!(
                f,
                "{backend} backend does not support external weights at value v{}",
                value.0
            ),
            Self::MissingConstantData { backend, value } => write!(
                f,
                "{backend} backend requires inline float32 data for constant value v{}",
                value.0
            ),
            Self::ProfileViolation {
                backend,
                node,
                reason,
            } => write!(
                f,
                "{backend} backend profile violated at node n{}: {reason}",
                node.0
            ),
            Self::UnsupportedSoftmaxAxis { backend, node } => write!(
                f,
                "{backend} backend does not support the Softmax axis at node n{}",
                node.0
            ),
            Self::ExternalWeightResolution {
                backend,
                value,
                message,
            } => write!(
                f,
                "{backend} backend cannot load external weights for value v{}: {message}",
                value.0
            ),
            Self::Other { backend, message } => write!(f, "{backend} backend: {message}"),
        }
    }
}

impl std::error::Error for BackendError {}

impl From<ValidationError> for BackendError {
    fn from(value: ValidationError) -> Self {
        Self::Validation(value)
    }
}

impl From<OptimizeError> for BackendError {
    fn from(value: OptimizeError) -> Self {
        Self::Optimization(value)
    }
}

/// Returns a copy of `graph` in which every external FP32 or FP64 constant is
/// replaced by inline data read through `resolver`.
///
/// The static emitters embed constants into their output, so they resolve
/// package bytes at emission time. The graph is validated together with the
/// resolver first. Quantized and 16-bit external data stay unsupported.
pub fn inline_external_weights<R: WeightResolver>(
    graph: &Graph,
    resolver: &R,
    backend: &str,
) -> Result<Graph, BackendError> {
    inline_selected_external_weights(graph, resolver, backend, |_| true)
}

/// Like [`inline_external_weights`], limited to the values `select` accepts.
/// Other external references stay as they are.
// links: DES-VAL-004
// satisfies: REQ-VAL-009
pub fn inline_selected_external_weights<R: WeightResolver>(
    graph: &Graph,
    resolver: &R,
    backend: &str,
    select: impl Fn(ValueId) -> bool,
) -> Result<Graph, BackendError> {
    graph.validate_with_resolver(resolver)?;
    let mut inlined = graph.clone();
    for value in &mut inlined.values {
        let Some(TensorData::External(reference)) = value.data.as_ref() else {
            continue;
        };
        if !select(value.id) {
            continue;
        }
        if value.tensor.quantization.is_some() {
            return Err(BackendError::UnsupportedQuantization {
                backend: std::borrow::Cow::Owned(backend.to_string()),
                value: value.id,
            });
        }
        let width = match (&reference.storage_dtype, &value.tensor.dtype) {
            (WeightStorageDType::Float32, DType::Float32) => 4,
            (WeightStorageDType::Float64, DType::Float64) => 8,
            _ => {
                return Err(BackendError::UnsupportedExternalWeights {
                    backend: std::borrow::Cow::Owned(backend.to_string()),
                    value: value.id,
                })
            }
        };
        let resolution_error = |message: String| BackendError::ExternalWeightResolution {
            backend: std::borrow::Cow::Owned(backend.to_string()),
            value: value.id,
            message,
        };
        let bytes = resolver
            .resolve(reference)
            .map_err(|error| resolution_error(error.to_string()))?;
        if bytes.len() % width != 0 || bytes.len() / width != reference.element_count {
            return Err(resolution_error(format!(
                "resolver returned {} bytes for {} {} elements",
                bytes.len(),
                reference.element_count,
                value.tensor.dtype
            )));
        }
        let data = if width == 8 {
            let data = bytes
                .chunks_exact(8)
                .map(|chunk| f64::from_le_bytes(chunk.try_into().expect("eight-byte chunk")))
                .collect::<Vec<_>>();
            if data.iter().any(|element| !element.is_finite()) {
                return Err(resolution_error("values must be finite".to_string()));
            }
            TensorData::Float64(data)
        } else {
            let data = bytes
                .chunks_exact(4)
                .map(|chunk| f32::from_le_bytes([chunk[0], chunk[1], chunk[2], chunk[3]]))
                .collect::<Vec<_>>();
            if data.iter().any(|element| !element.is_finite()) {
                return Err(resolution_error("values must be finite".to_string()));
            }
            TensorData::Float32(data)
        };
        value.data = Some(data);
    }
    Ok(inlined)
}
