//! Runs G0-IR graphs on nm_lib through its C user API (`nm_api.h`).
//!
//! Checks the graph against the nm_lib profile, writes it as an nm_lib
//! model directory (`model.g0-ir.json` plus a `weights.girw` package) and
//! lets nm_lib import it; nm_lib lowers the graph itself. Graphs whose
//! weights already live in `.girw` packages keep them there; nm_lib reads the
//! packages directly. Only weights that feed an operation on constants alone
//! (such as the `Transpose` of a PyTorch `Linear` weight) are read, folded by
//! the optimizer and written to `weights.girw`. Linking needs the
//! static archive `//app/nm_lib/ffi:nm_api_static` (see `build.rs`).

use std::ffi::{CStr, CString};
use std::fmt;
use std::fs;
use std::io;
use std::os::raw::{c_char, c_int};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;

use crate::capabilities;
use g0_ir::backends::{inline_selected_external_weights, prepare, BackendError};
use g0_ir::serialization::json;
use g0_ir::{
    DType, FileWeightResolver, Graph, JsonError, Operation, TensorData, TensorValue,
    WeightPackageBuilder, WeightPackageError, WeightStorageDType,
};

/// File names nm_lib expects inside a model directory.
pub const MODEL_FILE: &str = "model.g0-ir.json";
pub const WEIGHTS_FILE: &str = "weights.girw";

#[repr(C)]
struct NmTensor {
    data: *mut f32,
    ndim: usize,
    dims: [usize; 4],
}

/// `NmDType` in `nm_input.h`.
const NM_DTYPE_FLOAT32: c_int = 0;
const NM_DTYPE_INT64: c_int = 1;
const NM_DTYPE_BOOL: c_int = 2;
const NM_INPUT_MAX_DIMS: usize = 6;

/// `NmInput` in `nm_input.h`: one borrowed, named model input.
#[repr(C)]
struct NmInput {
    name: *const c_char,
    dtype: c_int,
    data: *const std::ffi::c_void,
    ndim: usize,
    dims: [usize; NM_INPUT_MAX_DIMS],
}

type PredictInputs =
    unsafe extern "C" fn(*const NmNetwork, *const NmInput, usize, *mut NmTensor) -> c_int;

#[repr(C)]
struct NmNetwork {
    _private: [u8; 0],
}

extern "C" {
    #[link_name = "nm_network_import_graphir"]
    fn nm_network_import_g0_ir(path: *const c_char) -> *mut NmNetwork;
    fn nm_network_free(network: *mut NmNetwork);
    fn nm_network_predict(network: *const NmNetwork, inputs: NmTensor, out: *mut NmTensor)
        -> c_int;
    fn nm_network_predict_inputs(
        network: *const NmNetwork,
        inputs: *const NmInput,
        count: usize,
        out: *mut NmTensor,
    ) -> c_int;
    fn nm_network_predict_batches(
        network: *const NmNetwork,
        inputs: *const NmInput,
        count: usize,
        out: *mut NmTensor,
    ) -> c_int;
    #[link_name = "nm_network_export_graphir"]
    fn nm_network_export_g0_ir(network: *const NmNetwork, path: *const c_char) -> c_int;
    fn nm_tensor_numel(tensor: *const NmTensor) -> usize;
    fn nm_tensor_free(tensor: *mut NmTensor);
    fn nm_last_error() -> *const c_char;
}

/// Why a graph could not be handed to or run by nm_lib.
#[derive(Debug)]
pub enum NmLibError {
    /// The graph breaks the nm_lib profile.
    Backend(BackendError),
    Io(io::Error),
    Weights(WeightPackageError),
    Json(JsonError),
    /// The input length does not fit the model's example shape.
    InputShape {
        expected: Vec<usize>,
        len: usize,
    },
    /// Typed inputs that do not match the model's inputs by name, count or
    /// type.
    Inputs(String),
    /// nm_lib reported a failure; `message` is `nm_last_error()`.
    Native {
        function: &'static str,
        status: i32,
        message: String,
    },
}

impl fmt::Display for NmLibError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Backend(error) => write!(f, "{error}"),
            Self::Io(error) => write!(f, "{error}"),
            Self::Weights(error) => write!(f, "{error}"),
            Self::Json(error) => write!(f, "{error}"),
            Self::InputShape { expected, len } => write!(
                f,
                "{len} input values do not form a batch of examples shaped {expected:?}"
            ),
            Self::Inputs(message) => write!(f, "{message}"),
            Self::Native {
                function,
                status,
                message,
            } => write!(f, "{function} failed with status {status}: {message}"),
        }
    }
}

impl std::error::Error for NmLibError {}

impl From<BackendError> for NmLibError {
    fn from(error: BackendError) -> Self {
        Self::Backend(error)
    }
}

impl From<io::Error> for NmLibError {
    fn from(error: io::Error) -> Self {
        Self::Io(error)
    }
}

impl From<WeightPackageError> for NmLibError {
    fn from(error: WeightPackageError) -> Self {
        Self::Weights(error)
    }
}

impl From<JsonError> for NmLibError {
    fn from(error: JsonError) -> Self {
        Self::Json(error)
    }
}

fn native_error(function: &'static str, status: i32) -> NmLibError {
    // SAFETY: nm_last_error never returns NULL and the text stays valid until
    // the next nm_lib call on this thread.
    let message = unsafe { CStr::from_ptr(nm_last_error()) }
        .to_string_lossy()
        .into_owned();
    NmLibError::Native {
        function,
        status,
        message,
    }
}

/// Checks `graph` against the nm_lib profile and writes the optimized graph
/// as an nm_lib model directory. Inline float32 constants move into
/// `weights.girw`; external weights stay in their packages, whose relative
/// paths are resolved against the current directory. Returns the graph as
/// written.
pub fn write_model_dir(graph: &Graph, dir: &Path) -> Result<Graph, NmLibError> {
    write_model_dir_with_weights_root(graph, &std::env::current_dir()?, dir)
}

/// Like [`write_model_dir`], resolving relative external package paths against
/// `weights_root` (as a `FileWeightResolver` rooted there would). The written
/// document names those packages by absolute path.
// links: DES-NMLIB-003
// satisfies: REQ-NMLIB-003
pub fn write_model_dir_with_weights_root(
    graph: &Graph,
    weights_root: &Path,
    dir: &Path,
) -> Result<Graph, NmLibError> {
    crate::check_static(graph)?;
    let capabilities = capabilities();
    let graph = inline_foldable_weights(graph, weights_root)?;
    let mut graph = prepare(&graph, &capabilities)?.into_graph();
    for value in &mut graph.values {
        if let Some(TensorData::External(reference)) = &mut value.data {
            let package = PathBuf::from(&reference.package);
            let package = if package.is_absolute() {
                package
            } else {
                weights_root.join(package)
            };
            reference.package = fs::canonicalize(&package)?.to_string_lossy().into_owned();
        }
    }

    fs::create_dir_all(dir)?;
    let mut builder = WeightPackageBuilder::new();
    let mut constants = Vec::new();
    for value in &graph.values {
        if let Some(TensorData::Float32(data)) = &value.data {
            let bytes: Vec<u8> = data.iter().flat_map(|x| x.to_le_bytes()).collect();
            builder.add(
                format!(
                    "v{}.{}",
                    value.id.0,
                    value.name.as_deref().unwrap_or("constant")
                ),
                WeightStorageDType::Float32,
                data.len(),
                bytes,
            )?;
            constants.push(value.id);
        }
    }
    if constants.is_empty() {
        fs::write(dir.join(MODEL_FILE), json::to_json(&graph))?;
        return Ok(graph);
    }
    let references = builder.write_to(dir.join(WEIGHTS_FILE))?;
    for (id, mut reference) in constants.into_iter().zip(references) {
        reference.package = WEIGHTS_FILE.to_string();
        graph.values[id.0].data = Some(TensorData::External(reference));
    }
    fs::write(dir.join(MODEL_FILE), json::to_json(&graph))?;
    Ok(graph)
}

fn inline_foldable_weights(graph: &Graph, weights_root: &Path) -> Result<Graph, NmLibError> {
    let is_constant = |value: &g0_ir::ValueId| {
        graph.values[value.0]
            .producer
            .is_some_and(|producer| graph.nodes[producer.0].operation == Operation::Constant)
    };
    let mut selected = vec![false; graph.values.len()];
    for node in &graph.nodes {
        if node.inputs.is_empty() || !node.inputs.iter().all(is_constant) {
            continue;
        }
        for input in &node.inputs {
            if matches!(graph.values[input.0].data, Some(TensorData::External(_))) {
                selected[input.0] = true;
            }
        }
    }
    if !selected.contains(&true) {
        return Ok(graph.clone());
    }
    Ok(inline_selected_external_weights(
        graph,
        &FileWeightResolver::new(weights_root),
        "nm_lib",
        |value| selected[value.0],
    )?)
}

/// A model loaded into nm_lib, ready for inference.
///
/// Sessions are neither `Send` nor `Sync`: the native API does not document
/// the thread-safety of network handles and error reporting.
pub struct NmLibSession {
    network: NonNull<NmNetwork>,
    /// Input shape including the batch dimension, as the graph declares it.
    input_shape: Vec<usize>,
    /// Every graph input: name, type and declared shape.
    inputs: Vec<(String, DType, Vec<usize>)>,
}

impl NmLibSession {
    /// Loads an nm_lib model directory (`model.g0-ir.json`, `weights.girw`).
    pub fn load(dir: &Path) -> Result<Self, NmLibError> {
        Self::import(&dir.join(MODEL_FILE))
    }

    /// Imports a G0-IR JSON document. External weights are read from their
    /// `.girw` packages, relative paths resolved against the document's
    /// directory.
    // links: DES-NMLIB-003
    // satisfies: REQ-NMLIB-003
    pub fn import(path: &Path) -> Result<Self, NmLibError> {
        let document = fs::read_to_string(path)?;
        let graph = json::from_json(&document)?;
        crate::check_static(&graph)?;
        capabilities().check(&graph)?;
        let mut input_names = std::collections::HashSet::new();
        for input in &graph.inputs {
            let name = graph.values[input.0].name.as_deref().unwrap_or_default();
            if !input_names.insert(name) {
                return Err(NmLibError::Inputs(format!(
                    "duplicate model input name `{name}`"
                )));
            }
        }
        let input_shape = graph
            .inputs
            .first()
            .map(|input| graph.values[input.0].tensor.shape.clone())
            .unwrap_or_default();
        let inputs = graph
            .inputs
            .iter()
            .map(|input| {
                let value = &graph.values[input.0];
                (
                    value.name.clone().unwrap_or_default(),
                    value.tensor.dtype.clone(),
                    value.tensor.shape.clone(),
                )
            })
            .collect();

        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains a NUL byte"))?;
        // SAFETY: `c_path` is a valid C string for the duration of the call.
        let network = unsafe { nm_network_import_g0_ir(c_path.as_ptr()) };
        let network =
            NonNull::new(network).ok_or_else(|| native_error("nm_network_import_g0_ir", -1))?;
        Ok(Self {
            network,
            input_shape,
            inputs,
        })
    }

    /// Writes `graph` to `dir` (see [`write_model_dir`]) and loads it.
    pub fn from_graph(graph: &Graph, dir: &Path) -> Result<Self, NmLibError> {
        write_model_dir(graph, dir)?;
        Self::load(dir)
    }

    /// The graph's input shape; its first dimension is the batch.
    pub fn input_shape(&self) -> &[usize] {
        &self.input_shape
    }

    /// Name, type and declared shape of every graph input.
    pub fn inputs(&self) -> &[(String, DType, Vec<usize>)] {
        &self.inputs
    }

    /// Runs the model on typed inputs matched by their G0-IR names.
    pub fn predict_typed(&self, inputs: &[(&str, TensorValue)]) -> Result<Vec<f32>, NmLibError> {
        self.predict_native(inputs, false)
    }

    /// Like [`Self::predict_typed`] for any number of examples along the
    /// first dimension, running in chunks of the declared batch.
    pub fn predict_typed_batches(
        &self,
        inputs: &[(&str, TensorValue)],
    ) -> Result<Vec<f32>, NmLibError> {
        self.predict_native(inputs, true)
    }

    // links: DES-NMLIB-003
    // satisfies: REQ-NMLIB-004
    // satisfies: REQ-NMLIB-005
    fn predict_native(
        &self,
        inputs: &[(&str, TensorValue)],
        batches: bool,
    ) -> Result<Vec<f32>, NmLibError> {
        if inputs.len() != self.inputs.len() {
            return Err(NmLibError::Inputs(format!(
                "the model has {} inputs, {} given",
                self.inputs.len(),
                inputs.len()
            )));
        }
        let mut names = Vec::with_capacity(inputs.len());
        let mut bools = Vec::with_capacity(inputs.len());
        let mut native = Vec::with_capacity(inputs.len());
        let mut seen = std::collections::HashSet::new();
        let mut batch_size = None;
        for (name, value) in inputs {
            if !seen.insert(*name) {
                return Err(NmLibError::Inputs(format!("duplicate input `{name}`")));
            }
            let (_, dtype, shape) = self
                .inputs
                .iter()
                .find(|(input, _, _)| input == name)
                .ok_or_else(|| NmLibError::Inputs(format!("the model has no input `{name}`")))?;
            let (code, data): (c_int, *const std::ffi::c_void) = match (dtype, value) {
                (DType::Float32 | DType::BFloat16 | DType::Float16, TensorValue::F32(data)) => {
                    (NM_DTYPE_FLOAT32, data.as_ptr().cast())
                }
                (DType::Int64, TensorValue::I64(data)) => (NM_DTYPE_INT64, data.as_ptr().cast()),
                (DType::Bool, TensorValue::Bool(data)) => {
                    bools.push(
                        data.iter()
                            .map(|value| u8::from(*value))
                            .collect::<Vec<u8>>(),
                    );
                    (NM_DTYPE_BOOL, bools.last().unwrap().as_ptr().cast())
                }
                _ => {
                    return Err(NmLibError::Inputs(format!(
                        "input `{name}` is {}",
                        dtype.as_str()
                    )))
                }
            };
            let mut dims = [0usize; NM_INPUT_MAX_DIMS];
            if shape.len() > NM_INPUT_MAX_DIMS {
                return Err(NmLibError::Inputs(format!(
                    "input `{name}` has rank {}",
                    shape.len()
                )));
            }
            dims[..shape.len()].copy_from_slice(shape);
            if batches && shape.is_empty() {
                return Err(NmLibError::Inputs(format!(
                    "input `{name}` has no batch dimension"
                )));
            }
            let declared = shape
                .iter()
                .try_fold(1usize, |n, dim| n.checked_mul(*dim))
                .ok_or_else(|| NmLibError::Inputs(format!("input `{name}` shape overflows")))?;
            if (batches || self.inputs.len() == 1) && !shape.is_empty() {
                let example = declared / shape[0].max(1);
                if example == 0 || value.len() % example != 0 || value.is_empty() {
                    return Err(NmLibError::InputShape {
                        expected: shape[1..].to_vec(),
                        len: value.len(),
                    });
                }
                dims[0] = value.len() / example;
                if batches
                    && batch_size
                        .replace(dims[0])
                        .is_some_and(|size| size != dims[0])
                {
                    return Err(NmLibError::Inputs("input batch sizes differ".into()));
                }
            } else if value.len() != declared {
                return Err(NmLibError::InputShape {
                    expected: shape.clone(),
                    len: value.len(),
                });
            }
            names.push(CString::new(*name).map_err(|_| {
                NmLibError::Inputs(format!("input name `{name}` contains a NUL byte"))
            })?);
            native.push(NmInput {
                name: names.last().unwrap().as_ptr(),
                dtype: code,
                data,
                ndim: shape.len(),
                dims,
            });
        }
        let mut out = NmTensor {
            data: std::ptr::null_mut(),
            ndim: 0,
            dims: [0; 4],
        };
        let (function, call): (&'static str, PredictInputs) = if batches {
            ("nm_network_predict_batches", nm_network_predict_batches)
        } else {
            ("nm_network_predict_inputs", nm_network_predict_inputs)
        };
        let status = unsafe {
            call(
                self.network.as_ptr(),
                native.as_ptr(),
                native.len(),
                &mut out,
            )
        };
        if status != 0 {
            return Err(native_error(function, status));
        }
        unsafe { take_output(&mut out, function) }
    }

    /// Writes the model as nm_lib holds it as one G0-IR document with
    /// inline weights (`nm_network_export_g0_ir`).
    // links: DES-NMLIB-003
    // satisfies: REQ-NMLIB-006
    pub fn export_g0_ir(&self, path: &Path) -> Result<(), NmLibError> {
        let c_path = CString::new(path.to_string_lossy().as_bytes())
            .map_err(|_| io::Error::new(io::ErrorKind::InvalidInput, "path contains a NUL byte"))?;
        let status = unsafe { nm_network_export_g0_ir(self.network.as_ptr(), c_path.as_ptr()) };
        if status != 0 {
            return Err(native_error("nm_network_export_g0_ir", status));
        }
        Ok(())
    }

    /// Runs a batch of examples, row-major float32.
    pub fn predict(&self, input: &[f32]) -> Result<Vec<f32>, NmLibError> {
        let example = &self.input_shape[1.min(self.input_shape.len())..];
        let example_len = example
            .iter()
            .try_fold(1usize, |n, dim| n.checked_mul(*dim))
            .ok_or_else(|| NmLibError::Inputs("input shape overflows".into()))?;
        if self.input_shape.len() < 2
            || self.input_shape.len() > 4
            || example_len == 0
            || input.is_empty()
            || input.len() % example_len != 0
        {
            return Err(NmLibError::InputShape {
                expected: example.to_vec(),
                len: input.len(),
            });
        }
        let mut dims = [0usize; 4];
        dims[0] = input.len() / example_len;
        dims[1..self.input_shape.len()].copy_from_slice(example);
        let inputs = NmTensor {
            data: input.as_ptr() as *mut f32,
            ndim: self.input_shape.len(),
            dims,
        };
        let mut out = NmTensor {
            data: std::ptr::null_mut(),
            ndim: 0,
            dims: [0; 4],
        };
        let status = unsafe { nm_network_predict(self.network.as_ptr(), inputs, &mut out) };
        if status != 0 {
            return Err(native_error("nm_network_predict", status));
        }
        unsafe { take_output(&mut out, "nm_network_predict") }
    }
}

unsafe fn take_output(out: &mut NmTensor, function: &'static str) -> Result<Vec<f32>, NmLibError> {
    let len = unsafe { nm_tensor_numel(out) };
    let result = if len == 0 {
        Ok(Vec::new())
    } else if out.data.is_null() {
        Err(NmLibError::Native {
            function,
            status: -1,
            message: "null output data".into(),
        })
    } else {
        Ok(unsafe { std::slice::from_raw_parts(out.data, len) }.to_vec())
    };
    unsafe { nm_tensor_free(out) };
    result
}

impl Drop for NmLibSession {
    fn drop(&mut self) {
        unsafe { nm_network_free(self.network.as_ptr()) }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    // clarifies: REQ-NMLIB-004
    // libtest-module: session::tests
    #[test]
    fn null_output_is_safe_for_empty_and_rejected_for_nonempty() {
        for (size, valid) in [(0, true), (1, false)] {
            let mut out = NmTensor {
                data: std::ptr::null_mut(),
                ndim: 1,
                dims: [size, 0, 0, 0],
            };
            let result = unsafe { take_output(&mut out, "test") };
            if valid {
                assert!(result.unwrap().is_empty());
            } else {
                assert!(matches!(result, Err(NmLibError::Native { .. })));
            }
        }
    }

    // clarifies: REQ-NMLIB-005
    // libtest-module: session::tests
    #[test]
    fn batched_scalar_is_rejected_before_native_call() {
        let session = std::mem::ManuallyDrop::new(NmLibSession {
            network: NonNull::dangling(),
            input_shape: vec![],
            inputs: vec![("scalar".into(), DType::Float32, vec![])],
        });
        let result = session.predict_typed_batches(&[("scalar", TensorValue::F32(vec![1.0]))]);
        assert!(
            matches!(result, Err(NmLibError::Inputs(message)) if message.contains("batch dimension"))
        );
    }
}
