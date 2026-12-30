//! Optional Burn frontend for G0-IR.
//!
//! [`capture`] records one call of a Burn module with `burn-capture` and lowers
//! the recorded operations to a validated, static G0-IR graph. Module
//! parameters keep their module path as the constant name; the
//! [`CaptureReport`] maps each path to its Burn `ParamId`.
//!
//! A captured graph is valid only for the input shapes it was captured with.
//! Another batch size needs another capture. Dynamic models use the ONNX or
//! PyTorch frontend.
//!
//! ```ignore
//! let captured = g0_ir_burn::capture(
//!     "mlp",
//!     &model,
//!     vec![Input::float32("x", [2, 4], vec![0.0; 8])],
//!     |model, ports| {
//!         let x = ports.float::<2>("x")?;
//!         ports.output_float("y", model.forward(x))
//!     },
//! )?;
//! println!("{}", captured.to_json());
//! ```

mod lower;

use std::any::Any;
use std::collections::HashMap;
use std::fmt;
use std::path::Path;

use burn::backend::Capture;
use burn::module::{Module, ModuleMapper, ModuleVisitor, Param, ParamId};
use burn::prelude::*;
use burn::tensor::TensorData as BurnData;
use burn_capture::TensorId;

pub use g0_ir;

/// The pinned Burn release.
pub const BURN_VERSION: &str = "0.22.1";

/// An error of the Burn frontend. Each variant names the affected port,
/// parameter path or Burn operation.
#[derive(Debug, Clone, PartialEq)]
pub enum BurnError {
    /// A port name that the capture did not declare.
    UnknownPort(String),
    /// Two inputs or two outputs with the same name.
    DuplicatePort(String),
    /// An input requested a second time.
    ConsumedPort(String),
    /// An input that the forward closure never requested.
    UnusedInput(String),
    /// A port whose rank, kind or data does not match its declaration.
    InvalidPort { port: String, reason: String },
    /// The forward closure declared no output.
    NoOutputs,
    /// The module lives on an autodiff device.
    AutodiffModule,
    /// A parameter whose recorded value cannot be matched to the graph.
    UnmatchedParameter { path: String, reason: String },
    /// A parameter or constant whose dtype the frontend does not export.
    UnsupportedDType { name: String, dtype: String },
    /// A Burn operation, variant or attribute outside the profile.
    Unsupported {
        operation: String,
        position: usize,
        reason: String,
    },
    /// The recorded and the lowered shape or dtype differ.
    Mismatch {
        operation: String,
        position: usize,
        reason: String,
    },
    /// An error reported by `burn-capture`.
    Capture(String),
    /// The lowered graph is invalid.
    Graph(String),
    /// Writing the weight package failed.
    Weights(String),
}

impl fmt::Display for BurnError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::UnknownPort(port) => write!(f, "port `{port}` is not declared"),
            Self::DuplicatePort(port) => write!(f, "port `{port}` is declared twice"),
            Self::ConsumedPort(port) => write!(f, "input `{port}` was already requested"),
            Self::UnusedInput(port) => {
                write!(f, "input `{port}` was declared but not requested")
            }
            Self::InvalidPort { port, reason } => write!(f, "port `{port}`: {reason}"),
            Self::NoOutputs => write!(f, "the capture declares no output"),
            Self::AutodiffModule => write!(
                f,
                "the module is on an autodiff device; capture its inference form \
                 (`model.valid()` or a module created on a non-autodiff device)"
            ),
            Self::UnmatchedParameter { path, reason } => {
                write!(f, "parameter `{path}`: {reason}")
            }
            Self::UnsupportedDType { name, dtype } => {
                write!(f, "`{name}`: dtype {dtype} is not supported")
            }
            Self::Unsupported {
                operation,
                position,
                reason,
            } => write!(
                f,
                "Burn operation {operation} at position {position}: {reason}"
            ),
            Self::Mismatch {
                operation,
                position,
                reason,
            } => write!(
                f,
                "Burn operation {operation} at position {position}: lowered value differs from the recording: {reason}"
            ),
            Self::Capture(reason) => write!(f, "capture failed: {reason}"),
            Self::Graph(reason) => write!(f, "invalid lowered graph: {reason}"),
            Self::Weights(reason) => write!(f, "weight package: {reason}"),
        }
    }
}

impl std::error::Error for BurnError {}

/// A named example input. Its shape and dtype become the graph input.
#[derive(Debug, Clone)]
pub struct Input {
    name: String,
    data: BurnData,
}

impl Input {
    pub fn float32(
        name: impl Into<String>,
        shape: impl Into<Vec<usize>>,
        values: Vec<f32>,
    ) -> Self {
        Self::new(name, BurnData::new(values, shape.into()))
    }

    pub fn int64(name: impl Into<String>, shape: impl Into<Vec<usize>>, values: Vec<i64>) -> Self {
        Self::new(name, BurnData::new(values, shape.into()))
    }

    pub fn int32(name: impl Into<String>, shape: impl Into<Vec<usize>>, values: Vec<i32>) -> Self {
        Self::new(name, BurnData::new(values, shape.into()))
    }

    pub fn bool(name: impl Into<String>, shape: impl Into<Vec<usize>>, values: Vec<bool>) -> Self {
        Self::new(name, BurnData::new(values, shape.into()))
    }

    /// An input from existing Burn data.
    pub fn new(name: impl Into<String>, data: BurnData) -> Self {
        Self {
            name: name.into(),
            data,
        }
    }

    pub fn name(&self) -> &str {
        &self.name
    }

    pub fn shape(&self) -> Vec<usize> {
        self.data.shape().to_vec()
    }
}

/// Access to the declared inputs and outputs inside the forward closure.
pub struct Ports<'a> {
    device: &'a Device,
    inputs: Vec<(Input, Option<TensorId>)>,
    outputs: Vec<(String, TensorId)>,
}

impl Ports<'_> {
    /// The capture device. Tensors created in the forward closure must use it.
    pub fn device(&self) -> &Device {
        self.device
    }

    fn take(&mut self, name: &str) -> Result<BurnData, BurnError> {
        let entry = self
            .inputs
            .iter_mut()
            .find(|(input, _)| input.name == name)
            .ok_or_else(|| BurnError::UnknownPort(name.to_string()))?;
        if entry.1.is_some() {
            return Err(BurnError::ConsumedPort(name.to_string()));
        }
        Ok(entry.0.data.clone())
    }

    fn rank<const D: usize>(name: &str, data: &BurnData) -> Result<(), BurnError> {
        if data.shape().num_dims() != D {
            return Err(BurnError::InvalidPort {
                port: name.to_string(),
                reason: format!(
                    "declared with rank {}, requested with rank {D}",
                    data.shape().num_dims()
                ),
            });
        }
        Ok(())
    }

    fn mark(&mut self, name: &str, id: TensorId) {
        if let Some(entry) = self.inputs.iter_mut().find(|(input, _)| input.name == name) {
            entry.1 = Some(id);
        }
    }

    fn kind(name: &str, data: &BurnData, expected: &str, ok: bool) -> Result<(), BurnError> {
        if !ok {
            return Err(BurnError::InvalidPort {
                port: name.to_string(),
                reason: format!("declared as {:?}, requested as {expected}", data.dtype()),
            });
        }
        Ok(())
    }

    /// The float input `name` on the capture device.
    pub fn float<const D: usize>(&mut self, name: &str) -> Result<Tensor<D>, BurnError> {
        let data = self.take(name)?;
        Self::rank::<D>(name, &data)?;
        Self::kind(name, &data, "float", data.dtype().is_float())?;
        let tensor = Tensor::<D>::from_data(data, &Device::flex()).to_device(self.device);
        self.mark(name, float_id(name, &tensor)?);
        Ok(tensor)
    }

    /// The integer input `name` on the capture device.
    pub fn int<const D: usize>(&mut self, name: &str) -> Result<Tensor<D, Int>, BurnError> {
        let data = self.take(name)?;
        Self::rank::<D>(name, &data)?;
        Self::kind(name, &data, "int", data.dtype().is_int())?;
        let tensor = Tensor::<D, Int>::from_data(data, &Device::flex()).to_device(self.device);
        self.mark(name, int_id(name, &tensor)?);
        Ok(tensor)
    }

    /// The Boolean input `name` on the capture device.
    pub fn bool<const D: usize>(&mut self, name: &str) -> Result<Tensor<D, Bool>, BurnError> {
        let data = self.take(name)?;
        Self::rank::<D>(name, &data)?;
        Self::kind(name, &data, "bool", data.dtype().is_bool())?;
        let tensor = Tensor::<D, Bool>::from_data(data, &Device::flex()).to_device(self.device);
        self.mark(name, bool_id(name, &tensor)?);
        Ok(tensor)
    }

    fn output(&mut self, name: &str, id: TensorId) -> Result<(), BurnError> {
        if self.outputs.iter().any(|(output, _)| output == name)
            || self.inputs.iter().any(|(input, _)| input.name == name)
        {
            return Err(BurnError::DuplicatePort(name.to_string()));
        }
        self.outputs.push((name.to_string(), id));
        Ok(())
    }

    /// Declare the float tensor as the next output `name`.
    pub fn output_float<const D: usize>(
        &mut self,
        name: &str,
        tensor: Tensor<D>,
    ) -> Result<(), BurnError> {
        let id = float_id(name, &tensor)?;
        self.output(name, id)
    }

    /// Declare the integer tensor as the next output `name`.
    pub fn output_int<const D: usize>(
        &mut self,
        name: &str,
        tensor: Tensor<D, Int>,
    ) -> Result<(), BurnError> {
        let id = int_id(name, &tensor)?;
        self.output(name, id)
    }

    /// Declare the Boolean tensor as the next output `name`.
    pub fn output_bool<const D: usize>(
        &mut self,
        name: &str,
        tensor: Tensor<D, Bool>,
    ) -> Result<(), BurnError> {
        let id = bool_id(name, &tensor)?;
        self.output(name, id)
    }
}

fn not_captured(name: &str) -> BurnError {
    BurnError::InvalidPort {
        port: name.to_string(),
        reason: "the tensor is not on the capture device".into(),
    }
}

fn float_id<const D: usize>(name: &str, tensor: &Tensor<D>) -> Result<TensorId, BurnError> {
    tensor
        .clone()
        .try_into_primitive::<Capture>()
        .map(|primitive| primitive.id())
        .map_err(|_| not_captured(name))
}

fn int_id<const D: usize>(name: &str, tensor: &Tensor<D, Int>) -> Result<TensorId, BurnError> {
    tensor
        .clone()
        .try_into_primitive::<Capture>()
        .map(|primitive| primitive.id())
        .map_err(|_| not_captured(name))
}

fn bool_id<const D: usize>(name: &str, tensor: &Tensor<D, Bool>) -> Result<TensorId, BurnError> {
    tensor
        .clone()
        .try_into_primitive::<Capture>()
        .map(|primitive| primitive.id())
        .map_err(|_| not_captured(name))
}

/// Declared inputs (name, tensor, shape) and outputs (name, tensor).
type Boundary = (Vec<(String, TensorId, Vec<usize>)>, Vec<(String, TensorId)>);

/// One module parameter as the visitor saw it on the capture device.
#[derive(Debug, Clone)]
pub(crate) struct Visited {
    pub path: String,
    pub param: ParamId,
    pub tensor: Option<TensorId>,
    pub shape: Vec<usize>,
}

#[derive(Default)]
struct Parameters {
    stack: Vec<String>,
    found: Vec<Visited>,
    reparameterized: Vec<String>,
}

impl ModuleVisitor for Parameters {
    fn enter_module(&mut self, name: &str, container: &str) {
        if container == "Reparameterization" {
            self.reparameterized.push(self.stack.join("."));
        }
        self.stack.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.stack.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let tensor = param.val();
        self.found.push(Visited {
            path: self.stack.join("."),
            param: param.id,
            tensor: tensor
                .clone()
                .try_into_primitive::<Capture>()
                .ok()
                .map(|p| p.id()),
            shape: tensor.dims().to_vec(),
        });
    }
}

/// The caller's parameter tensors by identifier, to undo the move of shared
/// running states after the capture.
#[derive(Default)]
struct Originals {
    tensors: HashMap<ParamId, Box<dyn Any>>,
}

impl ModuleVisitor for Originals {
    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        self.tensors.insert(param.id, Box::new(param.val()));
    }
}

impl ModuleMapper for Originals {
    fn map_float<const D: usize>(&mut self, param: Param<Tensor<D>>) -> Param<Tensor<D>> {
        match self
            .tensors
            .remove(&param.id)
            .map(|t| t.downcast::<Tensor<D>>())
        {
            Some(Ok(tensor)) => param.map(|_| *tensor),
            _ => param,
        }
    }
}

/// One module parameter in the capture report.
#[derive(Debug, Clone, PartialEq)]
pub struct ParameterEntry {
    /// All module paths of the parameter; the first is its name in the graph.
    pub paths: Vec<String>,
    /// Burn's parameter identifier.
    pub param_id: String,
    pub shape: Vec<usize>,
    pub dtype: g0_ir::DType,
    /// The graph value, or `None` if the captured call does not use it.
    pub value: Option<g0_ir::ValueId>,
}

/// A constant that is not a module parameter.
#[derive(Debug, Clone, PartialEq)]
pub struct ConstantEntry {
    pub name: String,
    pub shape: Vec<usize>,
    pub dtype: g0_ir::DType,
    pub value: g0_ir::ValueId,
}

/// Mapping between module paths, Burn identifiers and graph values.
#[derive(Debug, Clone, Default, PartialEq)]
pub struct CaptureReport {
    /// Parameters used by the captured call, in graph order.
    pub parameters: Vec<ParameterEntry>,
    /// Parameters of the module that the captured call does not use.
    pub unused: Vec<ParameterEntry>,
    /// Constants that are not module parameters.
    pub constants: Vec<ConstantEntry>,
}

impl CaptureReport {
    /// A line-based text form: `parameter <path> <param id> <shape> <dtype> <value>`.
    pub fn to_text(&self) -> String {
        let mut text = String::new();
        let shape = |s: &[usize]| {
            s.iter()
                .map(|d| d.to_string())
                .collect::<Vec<_>>()
                .join("x")
        };
        for (kind, entries) in [("parameter", &self.parameters), ("unused", &self.unused)] {
            for entry in entries {
                text += &format!(
                    "{kind} {} {} [{}] {} {}\n",
                    entry.paths.join(","),
                    entry.param_id,
                    shape(&entry.shape),
                    entry.dtype,
                    entry.value.map_or("-".to_string(), |v| v.0.to_string())
                );
            }
        }
        for entry in &self.constants {
            text += &format!(
                "constant {} [{}] {} {}\n",
                entry.name,
                shape(&entry.shape),
                entry.dtype,
                entry.value.0
            );
        }
        text
    }
}

/// A captured, lowered and validated static graph with its report.
#[derive(Debug, Clone)]
pub struct Captured {
    pub graph: g0_ir::Graph,
    pub report: CaptureReport,
}

impl Captured {
    /// The canonical G0-IR JSON document with inline weights.
    pub fn to_json(&self) -> String {
        g0_ir::serialization::json::to_json(&self.graph)
    }

    /// Move every float32 parameter into the weight package `directory/package`
    /// and return the graph that refers to it. Entry names are module paths.
    /// The package is written to a temporary file and renamed, so a failed
    /// export leaves no incomplete package.
    // links: DES-BURN-003
    // satisfies: REQ-BURN-005
    pub fn with_weight_package(
        &self,
        directory: impl AsRef<Path>,
        package: &str,
    ) -> Result<g0_ir::Graph, BurnError> {
        use g0_ir::{TensorData, WeightPackageBuilder, WeightStorageDType};
        let directory = directory.as_ref();
        let mut builder = WeightPackageBuilder::new();
        let mut moved = Vec::new();
        for entry in &self.report.parameters {
            let Some(value) = entry.value else { continue };
            let Some(TensorData::Float32(data)) = &self.graph.values[value.0].data else {
                return Err(BurnError::UnsupportedDType {
                    name: entry.paths[0].clone(),
                    dtype: entry.dtype.to_string(),
                });
            };
            let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_le_bytes()).collect();
            builder
                .add(
                    &entry.paths[0],
                    WeightStorageDType::Float32,
                    data.len(),
                    bytes,
                )
                .map_err(|e| BurnError::Weights(e.to_string()))?;
            moved.push(value);
        }
        let temporary = directory.join(format!(".{package}.partial"));
        let references = builder
            .write_to(&temporary)
            .map_err(|e| BurnError::Weights(e.to_string()))?;
        let mut graph = self.graph.clone();
        for (value, mut reference) in moved.into_iter().zip(references) {
            reference.package = package.to_string();
            graph.values[value.0].data = Some(TensorData::External(reference));
        }
        if let Err(error) = graph.validate() {
            let _ = std::fs::remove_file(&temporary);
            return Err(BurnError::Graph(error.to_string()));
        }
        std::fs::rename(&temporary, directory.join(package)).map_err(|e| {
            let _ = std::fs::remove_file(&temporary);
            BurnError::Weights(e.to_string())
        })?;
        Ok(graph)
    }
}

/// Capture one call of `model` with the declared inputs and lower it.
///
/// The closure requests each input once through [`Ports`] and declares the
/// outputs in order. Tensors created inside it are recorded as constants.
/// The module must be in its inference form: a module on an autodiff device
/// is rejected.
// links: DES-BURN-001
// satisfies: REQ-BURN-001
// satisfies: REQ-BURN-002
// satisfies: REQ-BURN-006
pub fn capture<M, F>(
    name: &str,
    model: &M,
    inputs: Vec<Input>,
    forward: F,
) -> Result<Captured, BurnError>
where
    M: Module,
    F: FnOnce(&M, &mut Ports) -> Result<(), BurnError>,
{
    if model.devices().iter().any(|device| device.is_autodiff()) {
        return Err(BurnError::AutodiffModule);
    }
    for (i, input) in inputs.iter().enumerate() {
        if inputs[..i].iter().any(|other| other.name == input.name) {
            return Err(BurnError::DuplicatePort(input.name.clone()));
        }
        lower::dtype(&input.name, input.data.dtype())?;
    }
    let device = Device::capture();
    let mut visited = Parameters::default();
    let mut outcome: Result<Boundary, BurnError> = Err(BurnError::NoOutputs);
    let captured = device.capture_scope(|scope| {
        // Running states (batch-norm statistics) share their storage
        // between clones, so moving the clone would move the caller's
        // module too. Keep the original tensors and put them back.
        let mut originals = Originals::default();
        model.visit(&mut originals);
        let module = model.clone().to_device(&device);
        module.visit(&mut visited);
        let mut ports = Ports {
            device: &device,
            inputs: inputs.into_iter().map(|input| (input, None)).collect(),
            outputs: Vec::new(),
        };
        let called = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            forward(&module, &mut ports)
        }));
        let result = match called {
            Ok(result) => result,
            Err(panic) => {
                // Put the caller's running states back before unwinding.
                drop(ports);
                let _restored = module.map(&mut originals);
                std::panic::resume_unwind(panic);
            }
        };
        let result = result.and_then(|()| {
            if let Some((input, _)) = ports.inputs.iter().find(|(_, id)| id.is_none()) {
                return Err(BurnError::UnusedInput(input.name.clone()));
            }
            if ports.outputs.is_empty() {
                return Err(BurnError::NoOutputs);
            }
            Ok(())
        });
        let completed = match result {
            Ok(()) => {
                let inputs: Vec<_> = ports
                    .inputs
                    .iter()
                    .map(|(input, id)| (input.name.clone(), id.unwrap(), input.shape()))
                    .collect();
                let ids: Vec<_> = inputs.iter().map(|(_, id, _)| *id).collect();
                let mut outputs: Vec<TensorId> = Vec::new();
                for (_, id) in &ports.outputs {
                    if !outputs.contains(id) {
                        outputs.push(*id);
                    }
                }
                outcome = Ok((inputs, ports.outputs.clone()));
                scope.complete(ids, outputs)
            }
            Err(error) => {
                outcome = Err(error);
                scope.complete([], [])
            }
        };
        drop(ports);
        let _restored = module.map(&mut originals);
        completed
    });
    let (inputs, outputs) = outcome?;
    let captured = captured.map_err(|e| BurnError::Capture(e.to_string()))?;
    if let Some(path) = visited.reparameterized.first() {
        return Err(BurnError::UnmatchedParameter {
            path: path.clone(),
            reason: "the recorded value is computed by a reparameterization".into(),
        });
    }
    lower::lower(name, &captured, &inputs, &outputs, &visited.found)
}
