use crate::backends::capabilities::KNOWN_OPSET_VERSIONS;
use crate::backends::{
    inline_selected_external_weights, reject_args, Backend, BackendError, BackendOutput,
    Capabilities, EmitOptions,
};
use crate::emitters::rust::PackedWeights;
use crate::graph::{Graph, Operation, TensorData};
use crate::types::{DType, WeightStorageDType};
use crate::weights::{FileWeightResolver, WeightResolver};

const BACKEND: &str = "rust";

/// The Rust profile as data: every operation, `float32` arithmetic with
/// integer and boolean values where the executable profile allows them, any
/// number of outputs, and constant data that is inline or, with `--weights`,
/// in a `float32` or linearly quantized integer weight package. [`emit`] also
/// checks per-operation dtype roles, which a profile cannot express, and
/// accepts quantization on `float32` constants only.
pub fn capabilities() -> Capabilities {
    let mut profile = Capabilities::new(BACKEND)
        .with_opset_versions(KNOWN_OPSET_VERSIONS)
        .with_operations(Operation::ALL.iter().cloned())
        .with_dtypes([
            DType::Float32,
            DType::Float64,
            DType::Int32,
            DType::Int64,
            DType::Bool,
        ])
        .with_quantization(true)
        .with_external_weights([
            WeightStorageDType::Float32,
            WeightStorageDType::Float64,
            WeightStorageDType::Int4,
            WeightStorageDType::UInt4,
            WeightStorageDType::Int8,
            WeightStorageDType::UInt8,
        ])
        .with_multiple_outputs(true);
    profile.runtime_versions = vec![2];
    profile
}

/// Emit one prepared Scan cell and a standalone, bounded sequence driver.
// links: DES-DYN-003
// satisfies: REQ-DYN-011
pub(crate) fn emit_scan(model: crate::ScanModel, options: &EmitOptions) -> Result<String, String> {
    reject_args(BACKEND, options).map_err(|e| e.to_string())?;
    let mut body = model.body;
    body.name = "scan_cell".into();
    let size = |id: crate::ValueId| {
        crate::graph::checked_element_count(&body.values[id.0].tensor.shape)
            .ok_or("Scan element size overflow")
    };
    let carry = size(body.inputs[0])?;
    let element = size(body.inputs[1])?;
    let output = size(body.outputs[1])?;
    let mut source = if options.no_optimize {
        emit_unoptimized(&body)
    } else {
        emit(&body)
    }
    .map_err(|e| e.to_string())?;
    let fixed = match model.length {
        crate::RuntimeDimension::Fixed(length) => {
            format!("if steps != {length} {{ return Err(\"Scan length mismatch\".into()); }}")
        }
        _ => String::new(),
    };
    source.push_str(&format!(r#"
/// Execute the Scan with an explicit initial carry and iteration budget.
pub fn run_scan(initial: &[f32], sequence: &[f32], steps: usize, budget: usize) -> Result<(Vec<f32>, Vec<f32>), String> {{
    if steps > budget {{ return Err("Scan iteration budget exceeded".into()); }}
    {fixed}
    if initial.len() != {carry} || steps.checked_mul({element}) != Some(sequence.len()) {{
        return Err("Scan input length mismatch".into());
    }}
    let count = steps.checked_mul({output}).ok_or("Scan output size overflow")?;
    let mut collected = Vec::new();
    collected.try_reserve_exact(count).map_err(|e| e.to_string())?;
    let mut carry = initial.to_vec();
    for step in 0..steps {{
        let (next, sample) = run_scan_cell(&carry, &sequence[step * {element}..(step + 1) * {element}]);
        carry = next;
        collected.extend(sample);
    }}
    Ok((carry, collected))
}}
"#));
    Ok(source)
}

/// `g0-ir rust`: dependency-free Rust source.
#[derive(Clone, Copy, Debug, Default)]
pub struct RustBackend;

impl Backend for RustBackend {
    fn name(&self) -> &str {
        "rust"
    }

    fn description(&self) -> &str {
        "validate and emit Rust code"
    }

    fn capabilities(&self) -> Capabilities {
        capabilities()
    }

    // links: DES-RUST-004
    // satisfies: REQ-RUST-010
    // satisfies: REQ-RUST-011
    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        reject_args(BACKEND, options)?;
        match &options.weights_dir {
            Some(directory) => emit_with_weights(
                graph,
                &FileWeightResolver::new(directory),
                !options.no_optimize,
            ),
            None if options.no_optimize => emit_unoptimized(graph),
            None => emit(graph),
        }
        .map(BackendOutput::Text)
    }
}

// links: DES-RUST-004
// satisfies: REQ-RUST-010
pub fn validate(graph: &Graph) -> Result<(), BackendError> {
    super::memory::check_sizes(graph)?;
    graph.validate_executable_f32().map_err(BackendError::from)
}

// links: DES-RUST-001
// satisfies: REQ-RUST-001
// links: DES-RUST-004
// satisfies: REQ-RUST-011
pub fn emit(graph: &Graph) -> Result<String, BackendError> {
    super::memory::check_sizes(graph)?;
    graph.validate().map_err(BackendError::from)?;
    let optimized = crate::optimizer::optimize_with_options(
        graph,
        crate::optimizer::OptimizationOptions::all().with_fusions(),
    )?
    .graph;
    emit_unoptimized(&optimized)
}

/// Like [`emit`], but resolves external constants through `resolver` and
/// embeds their data into the generated source: `float32` weights as `f32`
/// data, linearly quantized integer weights (`int4`, `uint4`, `int8`,
/// `uint8`) in packed form, dequantized once on first use.
pub fn emit_with_resolver<R: WeightResolver>(
    graph: &Graph,
    resolver: &R,
) -> Result<String, BackendError> {
    emit_with_weights(graph, resolver, true)
}

// links: DES-QNT-002
// satisfies: REQ-QNT-007
// links: DES-RUST-003
// satisfies: REQ-RUST-008
fn emit_with_weights<R: WeightResolver>(
    graph: &Graph,
    resolver: &R,
    optimize: bool,
) -> Result<String, BackendError> {
    super::memory::check_sizes(graph)?;
    let graph = inline_selected_external_weights(graph, resolver, BACKEND, |value| {
        graph.values[value.0].tensor.quantization.is_none()
    })?;
    let graph = if optimize {
        crate::optimizer::optimize_with_options(
            &graph,
            crate::optimizer::OptimizationOptions::all().with_fusions(),
        )?
        .graph
    } else {
        graph
    };
    super::memory::check_sizes(&graph)?;
    let mut packed = Vec::new();
    for value in &graph.values {
        let Some(TensorData::External(reference)) = &value.data else {
            continue;
        };
        if value.tensor.quantization.is_none()
            || packed
                .iter()
                .any(|entry: &PackedWeights| entry.reference == *reference)
        {
            continue;
        }
        let resolution_error = |message: String| BackendError::ExternalWeightResolution {
            backend: std::borrow::Cow::Borrowed(BACKEND),
            value: value.id,
            message,
        };
        let bytes = resolver
            .resolve(reference)
            .map_err(|error| resolution_error(error.to_string()))?;
        let expected = reference
            .storage_dtype
            .bytes_for_elements(reference.element_count);
        if Some(bytes.len()) != expected {
            return Err(resolution_error(format!(
                "resolver returned {} bytes for {} {} elements",
                bytes.len(),
                reference.element_count,
                reference.storage_dtype
            )));
        }
        packed.push(PackedWeights {
            reference: reference.clone(),
            bytes,
        });
    }
    crate::emitters::rust::emit_rust_with_packed_weights(&graph, &packed)
        .map_err(BackendError::from)
}

/// Emits dependency-free Rust without applying G0-IR optimization passes.
// links: DES-RUST-004
// satisfies: REQ-RUST-011
pub fn emit_unoptimized(graph: &Graph) -> Result<String, BackendError> {
    super::memory::check_sizes(graph)?;
    crate::emitters::rust::emit_rust(graph).map_err(BackendError::from)
}
