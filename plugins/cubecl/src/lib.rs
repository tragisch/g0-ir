//! Optional CubeCL backend and concrete FP32 preparation.

use g0_ir::backends::{prepare, prepare_unoptimized, OperationLimits, ProfileRule};
use g0_ir::serialization::json;
use g0_ir::weights::{FileWeightResolver, WeightResolver};
use g0_ir::{
    Backend, BackendError, BackendOutput, Capabilities, DType, EmitOptions, ExecutionPlan, Graph,
    Operation, OutputFile, RuntimeGraph, ScanModel, TensorData, WeightStorageDType,
};

#[cfg(target_os = "macos")]
mod kernels;
mod relu;
#[cfg(target_os = "macos")]
mod runtime;
#[cfg(target_os = "macos")]
mod runtime_kernels;
#[cfg(target_os = "macos")]
mod scan;
#[cfg(target_os = "macos")]
mod session;
#[cfg(target_os = "macos")]
pub use runtime::{CubeClRuntimeSession, RuntimeSessionStats};
#[cfg(target_os = "macos")]
pub use scan::CubeClScanSession;
#[cfg(target_os = "macos")]
pub use session::{CubeClSession, SessionStats, SessionTiming};

const BACKEND: &str = "cubecl";

fn error(message: impl std::fmt::Display) -> BackendError {
    BackendError::Other {
        backend: BACKEND.into(),
        message: message.to_string(),
    }
}

pub struct CubeClBackend;

// links: DES-CUBECL-001
// satisfies: REQ-CUBECL-001
// satisfies: REQ-CUBECL-008
pub fn capabilities() -> Capabilities {
    let mut profile = Capabilities::new(BACKEND)
        .with_format_versions([4])
        .with_opset_versions([1, 2, 3, 4, 5])
        // `bool`, `Less` and `Where` only as the NaN-preserving ReLU (relu.rs).
        .with_dtypes([DType::Float32, DType::Bool])
        .with_operations([
            Operation::Input,
            Operation::Constant,
            Operation::MatMul,
            Operation::Add,
            Operation::Mul,
            Operation::Div,
            Operation::ReLU,
            Operation::Tanh,
            Operation::LayerNorm,
            Operation::Reshape,
            Operation::Transpose,
            Operation::Softmax,
            Operation::ReduceSum,
            Operation::ReduceMean,
            Operation::Less,
            Operation::Where,
        ])
        .with_limits(
            Operation::Softmax,
            OperationLimits::new().with_rule(ProfileRule::LastAxis),
        )
        .with_external_weights([WeightStorageDType::Float32])
        .with_multiple_outputs(true);
    // Runtime-size kernels bound the compiled variants by the model; Scan
    // programs run their concrete body once per step (scan.rs).
    profile.runtime_versions = vec![1, 2];
    profile
}

/// Check everything of a runtime model that does not depend on a bound shape:
/// the profile's operations and dtypes, state, outputs, ranks and layouts.
/// Extents, zero sizes and shape rules are checked when a shape is bound.
// links: DES-CUBECL-007
// satisfies: REQ-CUBECL-017
pub fn check_runtime_model(model: &RuntimeGraph) -> Result<(), BackendError> {
    capabilities().check_runtime(model)?;
    let graph = model.graph();
    relu::check_runtime(graph)?;
    if !graph.state.is_empty() {
        return Err(error("stateful graphs are unsupported"));
    }
    if graph.outputs.is_empty() {
        return Err(error("at least one output is required"));
    }
    for value in &graph.values {
        let rank = value.tensor.shape.len();
        if rank > 4 {
            return Err(error(format!(
                "unsupported rank {rank} for value {}",
                value.id.0
            )));
        }
        if value.tensor.layout.is_some() {
            return Err(error(format!(
                "explicit layout unsupported for value {}",
                value.id.0
            )));
        }
    }
    Ok(())
}

/// Prepare a validated concrete graph and check the static Metal profile.
// links: DES-CUBECL-002
// satisfies: REQ-CUBECL-002
pub fn prepare_graph(graph: &Graph, no_optimize: bool) -> Result<ExecutionPlan, BackendError> {
    if !graph.state.is_empty() {
        return Err(error("stateful graphs are unsupported"));
    }
    let graph = relu::rewrite(graph)?;
    let graph = graph.as_ref();
    let caps = capabilities();
    let plan = if no_optimize {
        prepare_unoptimized(graph, &caps)?
    } else {
        prepare(graph, &caps)?
    };
    if plan.graph().outputs.is_empty() {
        return Err(error("at least one output is required"));
    }
    for value in &plan.graph().values {
        let shape = &value.tensor.shape;
        let bytes = plan.memory_plan().tensors[value.id.0].bytes;
        // The kernels index with usize in CubeCL, which maps to u32 on Metal.
        // Leave room for excess threads in the final 64-thread workgroup.
        if shape.len() > 4 || shape.contains(&0) || bytes / 4 > (u32::MAX - 63) as usize {
            return Err(error(format!(
                "unsupported shape {:?} for value {}",
                shape, value.id.0
            )));
        }
        if value.tensor.layout.is_some() {
            return Err(error(format!(
                "explicit layout unsupported for value {}",
                value.id.0
            )));
        }
    }
    Ok(plan)
}

/// Load constant data. `known` data is already on the device or validated and is
/// skipped; it receives the byte size when the constant is part of the plan.
// links: DES-CUBECL-003
// satisfies: REQ-CUBECL-004
fn resolve_constants(
    original: &Graph,
    plan: &ExecutionPlan,
    weights: Option<&dyn WeightResolver>,
    known: &dyn Fn(&TensorData, Option<usize>) -> bool,
) -> Result<Vec<Option<Vec<f32>>>, BackendError> {
    // The core CLI validates external references before optimization. Preserve
    // that contract for direct callers even when dead constants disappear.
    for value in &original.values {
        if let Some(data @ TensorData::External(reference)) = &value.data {
            if !known(data, None)
                && !plan
                    .graph()
                    .values
                    .iter()
                    .any(|v| v.data.as_ref() == value.data.as_ref())
            {
                let resolver =
                    weights.ok_or_else(|| error("external weights require --weights"))?;
                resolver.resolve(reference).map_err(error)?;
            }
        }
    }
    plan.graph()
        .values
        .iter()
        .map(|value| {
            let bytes = plan.memory_plan().tensors[value.id.0].bytes;
            if value.data.as_ref().is_some_and(|d| known(d, Some(bytes))) {
                return Ok(None);
            }
            let data = match &value.data {
                Some(TensorData::Float32(values)) => values.clone(),
                Some(TensorData::External(reference)) => {
                    let resolver =
                        weights.ok_or_else(|| error("external weights require --weights"))?;
                    let bytes = resolver.resolve(reference).map_err(error)?;
                    if bytes.len() != plan.memory_plan().tensors[value.id.0].bytes {
                        return Err(error(format!(
                            "invalid byte length for weight {}",
                            value.id.0
                        )));
                    }
                    bytes
                        .as_chunks::<4>()
                        .0
                        .iter()
                        .map(|chunk| f32::from_le_bytes(*chunk))
                        .collect()
                }
                None => return Ok(None),
                Some(_) => return Err(error("unsupported constant storage")),
            };
            if !data.iter().all(|value| value.is_finite()) {
                return Err(error("weight values must be finite"));
            }
            Ok(Some(data))
        })
        .collect()
}

impl Backend for CubeClBackend {
    fn name(&self) -> &str {
        BACKEND
    }

    fn description(&self) -> &str {
        "prepare a concrete FP32 graph for native Metal"
    }

    fn capabilities(&self) -> Capabilities {
        capabilities()
    }

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        let bundle = bundle_arg(options)?;
        let plan = prepare_graph(graph, options.no_optimize)?;
        let resolver = options.weights_dir.as_ref().map(FileWeightResolver::new);
        resolve_constants(
            graph,
            &plan,
            resolver.as_ref().map(|r| r as &dyn WeightResolver),
            &|_, _| false,
        )?;
        let graph = json::to_json(plan.graph());
        Ok(bundled(graph, bundle))
    }

    /// Check a runtime model when it is loaded and pass the envelope on
    /// unchanged, with its symbols, bounds, ports and weight references.
    fn emit_runtime(
        &self,
        model: &RuntimeGraph,
        document: &str,
        options: &EmitOptions,
    ) -> Result<BackendOutput, BackendError> {
        let bundle = bundle_arg(options)?;
        check_runtime_model(model)?;
        // Constants keep their shapes in runtime models; check their storage.
        let resolver = options.weights_dir.as_ref().map(FileWeightResolver::new);
        for value in &model.graph().values {
            if let Some(TensorData::External(reference)) = &value.data {
                let resolver = resolver
                    .as_ref()
                    .ok_or_else(|| error("external weights require --weights"))?;
                let bytes = resolver.resolve(reference).map_err(error)?;
                let expected = value.tensor.shape.iter().product::<usize>() * 4;
                if bytes.len() != expected {
                    return Err(error(format!(
                        "invalid byte length for weight {}",
                        value.id.0
                    )));
                }
            }
        }
        Ok(bundled(document.to_string(), bundle))
    }

    /// Prepare the concrete body of a Scan program with the static profile
    /// and pass the program on unchanged.
    // links: DES-CUBECL-009
    // satisfies: REQ-CUBECL-019
    fn emit_scan(
        &self,
        model: &ScanModel,
        document: &str,
        options: &EmitOptions,
    ) -> Result<BackendOutput, BackendError> {
        let bundle = bundle_arg(options)?;
        let body = model.body();
        let plan = prepare_graph(body, options.no_optimize)?;
        if plan.graph().outputs.len() != 2 {
            return Err(error("Scan body must keep two outputs"));
        }
        let resolver = options.weights_dir.as_ref().map(FileWeightResolver::new);
        resolve_constants(
            body,
            &plan,
            resolver.as_ref().map(|r| r as &dyn WeightResolver),
            &|_, _| false,
        )?;
        Ok(bundled(document.to_string(), bundle))
    }
}

fn bundle_arg(options: &EmitOptions) -> Result<bool, BackendError> {
    match options.args.as_slice() {
        [] => Ok(false),
        [arg] if arg == "--bundle" => Ok(true),
        _ => Err(error("only --bundle is supported as a backend argument")),
    }
}

fn bundled(graph: String, bundle: bool) -> BackendOutput {
    if bundle {
        BackendOutput::Files(vec![OutputFile::new("graph.json", graph.into_bytes())])
    } else {
        BackendOutput::Text(graph)
    }
}
