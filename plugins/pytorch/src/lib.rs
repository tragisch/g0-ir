//! PyTorch backend: emits a Python module with one `torch.nn.Module` that
//! computes the graph with PyTorch operations.
//!
//! Graphs built with the Rust builder, exported from nm_lib or from PyTorch
//! itself run (and train) in PyTorch this way. Weights become parameters:
//! constants that a `MatMul`, `Conv2D`, normalization or `Gather` reads as
//! weights, and biases added to their results. Other constants (masks, fill
//! values, scales, running statistics, integer and boolean tensors) become
//! buffers. External `.girw` weights stay in their packages; the module reads
//! them by offset when it is created.
//!
//! Shapes are static as in G0-IR: the module runs at the declared shapes.

use std::fmt::Write;

use g0_ir::backends::capabilities::KNOWN_OPSET_VERSIONS;
use g0_ir::backends::{
    reject_args, Backend, BackendError, BackendOutput, Capabilities, EmitOptions,
};
use g0_ir::graph::{AttributeValue, Graph, Node, Operation, TensorData, ValueId};
use g0_ir::kernels;
use g0_ir::types::{DType, WeightStorageDType};

const BACKEND: &str = "PyTorch";

/// The PyTorch deployment profile lists individually supported operations
/// and dtypes. [`validate`] also restricts their combinations and rejects
/// stateful graphs. Outputs may be multiple; constants must have data and
/// quantization is unsupported.
// links: DES-TORCH-001
// satisfies: REQ-TORCH-001
pub fn capabilities() -> Capabilities {
    Capabilities::new(BACKEND)
        .with_opset_versions(KNOWN_OPSET_VERSIONS)
        .with_operations(Operation::ALL.iter().cloned())
        .with_dtypes(DType::ALL.iter().cloned())
        .with_external_weights([
            WeightStorageDType::Float32,
            WeightStorageDType::Float16,
            WeightStorageDType::BFloat16,
            WeightStorageDType::Float64,
        ])
        .with_multiple_outputs(true)
}

/// `g0-ir pytorch`: a Python module with one `torch.nn.Module`.
#[derive(Clone, Copy, Debug, Default)]
pub struct PyTorchBackend;

impl Backend for PyTorchBackend {
    fn name(&self) -> &str {
        "pytorch"
    }

    fn description(&self) -> &str {
        "validate and emit a PyTorch module (torch.nn.Module)"
    }

    fn capabilities(&self) -> Capabilities {
        capabilities()
    }

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        reject_args(BACKEND, options)?;
        let weights_dir = options
            .weights_dir
            .as_deref()
            .map(|directory| directory.to_string_lossy());
        emit_module(graph, weights_dir.as_deref()).map(BackendOutput::Text)
    }
}

/// Checks the PyTorch deployment profile ([`capabilities`]).
pub fn validate(graph: &Graph) -> Result<(), BackendError> {
    capabilities().check(graph)?;
    if !graph.state.is_empty() {
        return Err(BackendError::Other {
            backend: BACKEND.into(),
            message: "stateful graphs are not supported".into(),
        });
    }
    for node in &graph.nodes {
        if matches!(
            node.operation,
            Operation::Add | Operation::Sub | Operation::Mul
        ) && graph.values[node.inputs[0].0].tensor.dtype == DType::Bool
        {
            return Err(BackendError::UnsupportedDType {
                backend: BACKEND.into(),
                value: node.inputs[0],
                dtype: DType::Bool,
            });
        }
        if matches!(
            node.operation,
            Operation::Div
                | Operation::Neg
                | Operation::Exp
                | Operation::Sqrt
                | Operation::Log
                | Operation::Erf
                | Operation::Abs
                | Operation::Sin
                | Operation::Cos
                | Operation::Pow
                | Operation::Min
                | Operation::Max
                | Operation::Clip
                | Operation::ReLU
                | Operation::Sigmoid
                | Operation::Tanh
                | Operation::SiLU
                | Operation::GELU
                | Operation::MatMul
                | Operation::ReduceMean
                | Operation::ReduceSum
                | Operation::ReduceMax
                | Operation::ReduceMin
                | Operation::ArgMax
                | Operation::Conv2D
                | Operation::MaxPool2D
                | Operation::AveragePool2D
                | Operation::BatchNorm2D
                | Operation::LayerNorm
                | Operation::RMSNorm
                | Operation::Softmax
                | Operation::MaskedSoftmax
        ) {
            for input in &node.inputs {
                let dtype = &graph.values[input.0].tensor.dtype;
                if !matches!(
                    dtype,
                    DType::Float16 | DType::BFloat16 | DType::Float32 | DType::Float64
                ) {
                    return Err(BackendError::UnsupportedDType {
                        backend: BACKEND.into(),
                        value: *input,
                        dtype: dtype.clone(),
                    });
                }
            }
        }
    }
    Ok(())
}

/// Emits the PyTorch module for `graph` node by node. Unlike the other
/// backends it does not run G0-IR's optimizer first: folding would turn
/// weights into derived constants (a `Transpose` of a `Linear` weight, a
/// position table read by `Range`) that PyTorch could no longer train, and
/// the module should mirror the graph it came from.
pub fn emit(graph: &Graph) -> Result<String, BackendError> {
    emit_module(graph, None)
}

/// Like [`emit`]; the module reads relative weight packages from
/// `weights_dir` by default instead of the directory of the generated file.
pub fn emit_with_weights_dir(graph: &Graph, weights_dir: &str) -> Result<String, BackendError> {
    emit_module(graph, Some(weights_dir))
}

/// Emits the module for G0-IR's optimized form of `graph`, for inference.
pub fn emit_optimized(graph: &Graph) -> Result<String, BackendError> {
    graph.validate().map_err(BackendError::from)?;
    if !graph.state.is_empty() {
        return Err(BackendError::Other {
            backend: BACKEND.into(),
            message: "stateful graphs are not supported".into(),
        });
    }
    emit_module(&g0_ir::optimizer::optimize(graph)?, None)
}

// links: DES-TORCH-001
// satisfies: REQ-TORCH-002
// satisfies: REQ-TORCH-003
fn emit_module(graph: &Graph, weights_dir: Option<&str>) -> Result<String, BackendError> {
    validate(graph)?;
    let names = attribute_names(graph);
    let class = class_name(&graph.name);
    let mut code = String::new();
    let w = &mut code;

    line(w, 0, "# Generated by the G0-IR PyTorch backend.");
    line(
        w,
        0,
        &format!(
            "# Graph {}, opset {}.",
            python_string(&graph.name),
            graph.opset_version
        ),
    );
    line(w, 0, "# Requires Python 3.10+ and PyTorch 2.x.");
    line(w, 0, "from pathlib import Path");
    line(w, 0, "");
    line(w, 0, "import torch");
    line(w, 0, "import torch.nn.functional as F");
    line(w, 0, "from torch import nn");
    line(w, 0, "");
    match weights_dir {
        Some(dir) => line(w, 0, &format!("WEIGHTS_DIR = Path({})", python_string(dir))),
        None => line(w, 0, "WEIGHTS_DIR = Path(__file__).resolve().parent"),
    }
    line(w, 0, "");
    line(w, 0, "");
    line(
        w,
        0,
        "def _read_weights(weights_dir, package, offset, byte_length, dtype, shape):",
    );
    line(
        w,
        1,
        "\"\"\"Reads one tensor from a G0-IR .girw package (little endian).\"\"\"",
    );
    line(w, 1, "path = Path(package)");
    line(w, 1, "if not path.is_absolute():");
    line(w, 2, "path = Path(weights_dir) / path");
    line(w, 1, "with open(path, \"rb\") as file:");
    line(w, 2, "file.seek(offset)");
    line(w, 2, "data = bytearray(file.read(byte_length))");
    line(
        w,
        1,
        "return torch.frombuffer(data, dtype=dtype).reshape(shape).clone()",
    );
    line(w, 0, "");
    line(w, 0, "");
    line(w, 0, &format!("class {class}(nn.Module):"));
    line(
        w,
        1,
        &python_string(&format!(
            "G0-IR graph `{}` as a PyTorch module.",
            graph.name
        )),
    );
    line(w, 0, "");
    let input_names: Vec<String> = graph
        .inputs
        .iter()
        .map(|input| python_string(graph.values[input.0].name.as_deref().unwrap_or("")))
        .collect();
    let inputs_literal = if input_names.is_empty() {
        "()".to_string()
    } else {
        format!("({},)", input_names.join(", "))
    };
    line(w, 1, &format!("INPUTS = {inputs_literal}"));
    let mut mapping = Vec::new();
    for value in &graph.values {
        if let Some(name) = &names[value.id.0] {
            mapping.push(format!(
                "{}: {}",
                python_string(name),
                python_string(value.name.as_deref().unwrap_or(""))
            ));
        }
    }
    line(w, 1, "# Module attribute -> G0-IR value name.");
    line(w, 1, &format!("G0_IR_NAMES = {{{}}}", mapping.join(", ")));
    line(w, 0, "");
    line(w, 1, "def __init__(self, weights_dir=None):");
    line(w, 2, "super().__init__()");
    line(
        w,
        2,
        "weights_dir = WEIGHTS_DIR if weights_dir is None else Path(weights_dir)",
    );
    for value in &graph.values {
        let Some(name) = &names[value.id.0] else {
            continue;
        };
        let tensor = constant_expression(value)?;
        if is_parameter(graph, value.id) {
            line(w, 2, &format!("self.{name} = nn.Parameter({tensor})"));
        } else {
            line(
                w,
                2,
                &format!("self.register_buffer({}, {tensor})", python_string(name)),
            );
        }
    }
    line(w, 0, "");
    let arguments: Vec<String> = graph.inputs.iter().map(|id| var(*id)).collect();
    line(
        w,
        1,
        &format!(
            "def forward(self{}):",
            arguments
                .iter()
                .map(|argument| format!(", {argument}"))
                .collect::<String>()
        ),
    );
    for (input, argument) in graph.inputs.iter().zip(&arguments) {
        let value = &graph.values[input.0];
        line(
            w,
            2,
            &format!(
                "# {argument}: {} {} {:?}",
                value.name.as_deref().unwrap_or(""),
                value.tensor.dtype.as_str(),
                value.tensor.shape
            ),
        );
    }
    let order = g0_ir::validation::topological_order(graph).map_err(BackendError::Validation)?;
    for node_id in order {
        let node = &graph.nodes[node_id.0];
        if matches!(node.operation, Operation::Input) {
            continue;
        }
        if node.operation == Operation::Constant {
            let output = node.outputs[0];
            let name = names[output.0].as_ref().expect("constants have attributes");
            line(w, 2, &format!("{} = self.{name}", var(output)));
            continue;
        }
        for statement in node_statements(graph, node) {
            line(w, 2, &statement);
        }
    }
    let outputs: Vec<String> = graph.outputs.iter().map(|id| var(*id)).collect();
    if outputs.len() == 1 {
        line(w, 2, &format!("return {}", outputs[0]));
    } else {
        line(w, 2, &format!("return ({},)", outputs.join(", ")));
    }
    line(w, 0, "");
    line(w, 0, "");
    line(w, 0, &format!("Model = {class}"));
    Ok(code)
}

fn line(code: &mut String, indent: usize, text: &str) {
    if text.is_empty() {
        code.push('\n');
    } else {
        writeln!(code, "{}{text}", "    ".repeat(indent)).expect("write to string");
    }
}

fn var(value: ValueId) -> String {
    format!("v{}", value.0)
}

/// Unique Python attribute names for the constants.
fn attribute_names(graph: &Graph) -> Vec<Option<String>> {
    let mut used = std::collections::BTreeSet::new();
    graph
        .values
        .iter()
        .map(|value| {
            let constant = value
                .producer
                .is_some_and(|producer| graph.nodes[producer.0].operation == Operation::Constant);
            if !constant {
                return None;
            }
            let base = sanitize_identifier(value.name.as_deref().unwrap_or("constant"));
            let mut name = base.clone();
            let mut suffix = 1;
            while !used.insert(name.clone()) {
                suffix += 1;
                name = format!("{base}_{suffix}");
            }
            Some(name)
        })
        .collect()
}

fn class_name(graph: &str) -> String {
    let mut name = String::new();
    let mut upper = true;
    for character in graph.chars() {
        if character.is_ascii_alphanumeric() {
            if upper {
                name.push(character.to_ascii_uppercase());
            } else {
                name.push(character);
            }
            upper = false;
        } else {
            upper = true;
        }
    }
    if name.is_empty() || name.starts_with(|c: char| c.is_ascii_digit()) || python_keyword(&name) {
        name.insert_str(0, "Graph");
    }
    name
}

fn sanitize_identifier(name: &str) -> String {
    let mut identifier: String = name
        .chars()
        .map(|c| {
            if c.is_ascii_alphanumeric() || c == '_' {
                c
            } else {
                '_'
            }
        })
        .collect();
    if identifier.is_empty() || identifier.starts_with(|c: char| c.is_ascii_digit()) {
        identifier.insert(0, 'c');
    }
    // Names nn.Module or Python itself define.
    const RESERVED: &[&str] = &[
        "forward",
        "training",
        "INPUTS",
        "G0_IR_NAMES",
        "None",
        "True",
        "False",
        "cuda",
        "cpu",
        "to",
        "float",
        "half",
        "double",
        "eval",
        "train",
        "apply",
        "type",
        "zero_grad",
        "state_dict",
        "parameters",
        "buffers",
        "children",
        "modules",
        "register_buffer",
    ];
    if RESERVED.contains(&identifier.as_str())
        || python_keyword(&identifier)
        || identifier.starts_with("__")
    {
        identifier.insert_str(0, "c_");
    }
    identifier
}

fn python_keyword(name: &str) -> bool {
    matches!(
        name,
        "False"
            | "None"
            | "True"
            | "and"
            | "as"
            | "assert"
            | "async"
            | "await"
            | "break"
            | "class"
            | "continue"
            | "def"
            | "del"
            | "elif"
            | "else"
            | "except"
            | "finally"
            | "for"
            | "from"
            | "global"
            | "if"
            | "import"
            | "in"
            | "is"
            | "lambda"
            | "nonlocal"
            | "not"
            | "or"
            | "pass"
            | "raise"
            | "return"
            | "try"
            | "while"
            | "with"
            | "yield"
    )
}

fn python_string(value: &str) -> String {
    let mut result = String::from("\"");
    for character in value.chars() {
        match character {
            '\\' => result.push_str("\\\\"),
            '"' => result.push_str("\\\""),
            c if c.is_control() => write!(result, "\\u{:04x}", c as u32).unwrap(),
            c => result.push(c),
        }
    }
    result.push('"');
    result
}

fn torch_dtype(dtype: &DType) -> &'static str {
    match dtype {
        DType::Float16 => "torch.float16",
        DType::BFloat16 => "torch.bfloat16",
        DType::Float32 => "torch.float32",
        DType::Float64 => "torch.float64",
        DType::Int8 => "torch.int8",
        DType::UInt8 => "torch.uint8",
        DType::Int32 => "torch.int32",
        DType::Int64 => "torch.int64",
        DType::Bool => "torch.bool",
        _ => unreachable!("validated by PyTorch capabilities"),
    }
}

fn shape_tuple(shape: &[usize]) -> String {
    match shape.len() {
        0 => "()".to_string(),
        1 => format!("({},)", shape[0]),
        _ => format!(
            "({})",
            shape
                .iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

/// The constructor expression of a constant tensor.
fn constant_expression(value: &g0_ir::graph::Value) -> Result<String, BackendError> {
    let dtype = torch_dtype(&value.tensor.dtype);
    let shape = shape_tuple(&value.tensor.shape);
    Ok(match value.data.as_ref() {
        Some(TensorData::Float32(data)) => format!(
            "torch.tensor([{}], dtype=torch.float32){}.reshape({shape})",
            data.iter()
                .map(|x| format!("{x:?}"))
                .collect::<Vec<_>>()
                .join(", "),
            convert("torch.float32", dtype)
        ),
        Some(TensorData::Float64(data)) => format!(
            "torch.tensor([{}], dtype=torch.float64){}.reshape({shape})",
            data.iter()
                .map(|x| format!("{x:?}"))
                .collect::<Vec<_>>()
                .join(", "),
            convert("torch.float64", dtype)
        ),
        Some(TensorData::Int64(data)) => format!(
            "torch.tensor([{}], dtype=torch.int64){}.reshape({shape})",
            data.iter()
                .map(i64::to_string)
                .collect::<Vec<_>>()
                .join(", "),
            convert("torch.int64", dtype)
        ),
        Some(TensorData::Bool(data)) => format!(
            "torch.tensor([{}], dtype=torch.bool).reshape({shape})",
            data.iter()
                .map(|x| if *x { "True" } else { "False" })
                .collect::<Vec<_>>()
                .join(", ")
        ),
        Some(TensorData::External(reference)) => {
            let storage = match reference.storage_dtype {
                WeightStorageDType::Float16 => "torch.float16",
                WeightStorageDType::BFloat16 => "torch.bfloat16",
                WeightStorageDType::Float64 => "torch.float64",
                _ => "torch.float32",
            };
            format!(
                "_read_weights(weights_dir, {}, {}, {}, {storage}, {shape}){}",
                python_string(&reference.package),
                reference.offset,
                reference.byte_length,
                convert(storage, dtype)
            )
        }
        _ => {
            return Err(BackendError::MissingConstantData {
                backend: BACKEND.into(),
                value: value.id,
            })
        }
    })
}

/// `.to(dtype)` when the stored type differs from the tensor's.
fn convert(stored: &str, dtype: &str) -> String {
    if stored == dtype {
        String::new()
    } else {
        format!(".to({dtype})")
    }
}

fn producer(graph: &Graph, value: ValueId) -> Option<&Node> {
    graph.values[value.0]
        .producer
        .map(|producer| &graph.nodes[producer.0])
}

fn is_layout(operation: &Operation) -> bool {
    matches!(
        operation,
        Operation::Reshape
            | Operation::Transpose
            | Operation::Expand
            | Operation::Squeeze
            | Operation::Unsqueeze
    )
}

/// True if `value` comes from a MatMul or Conv2D through layout operations.
fn from_linear(graph: &Graph, mut value: ValueId) -> bool {
    while let Some(node) = producer(graph, value) {
        if matches!(node.operation, Operation::MatMul | Operation::Conv2D) {
            return true;
        }
        if !is_layout(&node.operation) {
            return false;
        }
        value = node.inputs[0];
    }
    false
}

/// Weights become parameters: a float constant that reaches, through layout
/// operations, a MatMul, the weight or bias of a Conv2D, the scale or bias of
/// a normalization, the table of a Gather, or a bias added to the result of a
/// MatMul or Conv2D.
// links: DES-TORCH-001
// satisfies: REQ-TORCH-003
fn is_parameter(graph: &Graph, constant: ValueId) -> bool {
    if !matches!(
        graph.values[constant.0].tensor.dtype,
        DType::Float32 | DType::Float16 | DType::BFloat16 | DType::Float64
    ) {
        return false;
    }
    let mut frontier = vec![constant];
    let mut seen = vec![false; graph.values.len()];
    while let Some(value) = frontier.pop() {
        if std::mem::replace(&mut seen[value.0], true) {
            continue;
        }
        for node in &graph.nodes {
            for (index, input) in node.inputs.iter().enumerate() {
                if *input != value {
                    continue;
                }
                let weight = match node.operation {
                    Operation::MatMul => true,
                    Operation::Conv2D => index >= 1,
                    Operation::LayerNorm | Operation::RMSNorm => index >= 1,
                    Operation::BatchNorm2D => index == 1 || index == 2,
                    Operation::Gather => index == 0,
                    Operation::Add | Operation::Sub => {
                        from_linear(graph, node.inputs[1 - index.min(1)])
                    }
                    _ => false,
                };
                if weight {
                    return true;
                }
                if is_layout(&node.operation) {
                    frontier.push(node.outputs[0]);
                }
            }
        }
    }
    false
}

fn shape(graph: &Graph, value: ValueId) -> &[usize] {
    &graph.values[value.0].tensor.shape
}

fn ints(node: &Node, name: &str) -> Option<Vec<i64>> {
    match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Some(values.clone()),
        Some(AttributeValue::Int(value)) => Some(vec![*value]),
        _ => None,
    }
}

fn int(node: &Node, name: &str) -> Option<i64> {
    match node.attributes.get(name) {
        Some(AttributeValue::Int(value)) => Some(*value),
        _ => None,
    }
}

fn float(node: &Node, name: &str, default: f64) -> f64 {
    match node.attributes.get(name) {
        Some(AttributeValue::Float(value)) => *value,
        Some(AttributeValue::Int(value)) => *value as f64,
        _ => default,
    }
}

fn boolean(node: &Node, name: &str, default: bool) -> bool {
    match node.attributes.get(name) {
        Some(AttributeValue::Bool(value)) => *value,
        _ => default,
    }
}

fn normalize(axis: i64, rank: usize) -> usize {
    if axis < 0 {
        (axis + rank as i64) as usize
    } else {
        axis as usize
    }
}

fn axes_tuple(axes: &[usize]) -> String {
    match axes.len() {
        1 => format!("({},)", axes[0]),
        _ => format!(
            "({})",
            axes.iter()
                .map(usize::to_string)
                .collect::<Vec<_>>()
                .join(", ")
        ),
    }
}

fn python_float(value: f64) -> String {
    if value.is_finite() {
        format!("{value:?}")
    } else if value.is_nan() {
        "float(\"nan\")".to_string()
    } else if value > 0.0 {
        "float(\"inf\")".to_string()
    } else {
        "float(\"-inf\")".to_string()
    }
}

/// `[top, left, bottom, right]` pads as F.pad's `(left, right, top, bottom)`.
fn pads_2d(node: &Node) -> [i64; 4] {
    let pads = ints(node, "pads").unwrap_or_else(|| vec![0, 0, 0, 0]);
    [pads[1], pads[3], pads[0], pads[2]]
}

/// Python statements that compute the node's output.
fn node_statements(graph: &Graph, node: &Node) -> Vec<String> {
    let out = var(node.outputs[0]);
    let input = |index: usize| var(node.inputs[index]);
    let out_shape = shape(graph, node.outputs[0]);
    let rank0 = |index: usize| shape(graph, node.inputs[index]).len();
    let assign = |expression: String| vec![format!("{out} = {expression}")];
    let binary = |operator: &str| assign(format!("{} {operator} {}", input(0), input(1)));
    let unary = |function: &str| assign(format!("{function}({})", input(0)));
    match node.operation {
        Operation::Input | Operation::Constant => Vec::new(),
        Operation::Add => binary("+"),
        Operation::Sub => binary("-"),
        Operation::Mul => binary("*"),
        Operation::Div => binary("/"),
        Operation::Neg => assign(format!("-{}", input(0))),
        Operation::Exp => unary("torch.exp"),
        Operation::Sqrt => unary("torch.sqrt"),
        Operation::Log => unary("torch.log"),
        Operation::Erf => unary("torch.erf"),
        Operation::Abs => unary("torch.abs"),
        Operation::Sin => unary("torch.sin"),
        Operation::Cos => unary("torch.cos"),
        Operation::Pow => assign(format!("torch.pow({}, {})", input(0), input(1))),
        Operation::Min => assign(format!("torch.minimum({}, {})", input(0), input(1))),
        Operation::Max => assign(format!("torch.maximum({}, {})", input(0), input(1))),
        Operation::Clip => {
            let bound = |name: &str| match node.attributes.get(name) {
                Some(AttributeValue::Float(value)) => python_float(*value),
                Some(AttributeValue::Int(value)) => python_float(*value as f64),
                _ => "None".to_string(),
            };
            assign(format!(
                "torch.clamp({}, min={}, max={})",
                input(0),
                bound("min"),
                bound("max")
            ))
        }
        Operation::ArgMax => {
            let axis = normalize(int(node, "axis").unwrap_or(0), rank0(0));
            assign(format!(
                "torch.argmax({}, dim={axis}, keepdim={})",
                input(0),
                if boolean(node, "keepdims", true) {
                    "True"
                } else {
                    "False"
                }
            ))
        }
        Operation::ReLU => unary("torch.relu"),
        Operation::Sigmoid => unary("torch.sigmoid"),
        Operation::Tanh => unary("torch.tanh"),
        Operation::SiLU => unary("F.silu"),
        Operation::GELU => {
            let exact = matches!(
                node.attributes.get("approximate"),
                Some(AttributeValue::String(mode)) if mode == "none"
            );
            if exact {
                assign(format!("F.gelu({})", input(0)))
            } else {
                assign(format!("F.gelu({}, approximate=\"tanh\")", input(0)))
            }
        }
        Operation::MatMul => assign(format!("torch.matmul({}, {})", input(0), input(1))),
        Operation::ReduceMean
        | Operation::ReduceSum
        | Operation::ReduceMax
        | Operation::ReduceMin => {
            let rank = rank0(0);
            let mut axes: Vec<usize> = ints(node, "axes")
                .unwrap_or_default()
                .into_iter()
                .map(|axis| normalize(axis, rank))
                .collect();
            axes.sort_unstable();
            let function = match node.operation {
                Operation::ReduceMean => "torch.mean",
                Operation::ReduceSum => "torch.sum",
                Operation::ReduceMin => "torch.amin",
                _ => "torch.amax",
            };
            assign(format!(
                "{function}({}, dim={}, keepdim={})",
                input(0),
                axes_tuple(&axes),
                if boolean(node, "keepdims", true) {
                    "True"
                } else {
                    "False"
                }
            ))
        }
        Operation::Concat => {
            let axis = normalize(int(node, "axis").unwrap_or(0), rank0(0));
            let parts: Vec<String> = (0..node.inputs.len()).map(input).collect();
            assign(format!("torch.cat([{}], dim={axis})", parts.join(", ")))
        }
        Operation::Gather => {
            let axis = normalize(int(node, "axis").unwrap_or(0), rank0(0));
            let dim = shape(graph, node.inputs[0])[axis];
            vec![
                format!("{out} = {}.reshape(-1).to(torch.int64)", input(1)),
                format!("{out} = torch.where({out} < 0, {out} + {dim}, {out})"),
                format!(
                    "{out} = torch.index_select({}, {axis}, {out}).reshape({})",
                    input(0),
                    shape_tuple(out_shape)
                ),
            ]
        }
        Operation::Slice => {
            let input_shape = shape(graph, node.inputs[0]);
            let rank = input_shape.len();
            let starts = ints(node, "starts").unwrap_or_default();
            let axes: Vec<usize> = ints(node, "axes")
                .unwrap_or_else(|| (0..starts.len() as i64).collect())
                .into_iter()
                .map(|axis| normalize(axis, rank))
                .collect();
            let steps = ints(node, "steps").unwrap_or_else(|| vec![1; starts.len()]);
            let plan = kernels::slice_plan(input_shape, &starts, &axes, &steps);
            let mut statements = vec![format!("{out} = {}", input(0))];
            let mut keys = Vec::new();
            for (axis, (start, step)) in plan.iter().enumerate() {
                let count = out_shape[axis] as i64;
                if !axes.contains(&axis) || *step < 0 {
                    keys.push(":".to_string());
                    continue;
                }
                let end = start + (count - 1).max(0) * step + 1;
                let end = if count == 0 { *start } else { end };
                keys.push(if *step == 1 {
                    format!("{start}:{end}")
                } else {
                    format!("{start}:{end}:{step}")
                });
            }
            if keys.iter().any(|key| key != ":") {
                statements.push(format!("{out} = {out}[{}]", keys.join(", ")));
            }
            for (axis, (start, step)) in plan.iter().enumerate() {
                if axes.contains(&axis) && *step < 0 {
                    let count = out_shape[axis] as i64;
                    statements.push(format!(
                        "{out} = torch.index_select({out}, {axis}, torch.arange({start}, {}, {step}))",
                        start + count * step
                    ));
                }
            }
            statements
        }
        Operation::Expand => assign(format!(
            "torch.broadcast_to({}, {})",
            input(0),
            shape_tuple(out_shape)
        )),
        Operation::Reshape | Operation::Squeeze | Operation::Unsqueeze => {
            assign(format!("{}.reshape({})", input(0), shape_tuple(out_shape)))
        }
        Operation::Transpose => {
            let perm = ints(node, "perm").unwrap_or_default();
            assign(format!(
                "{}.permute({})",
                input(0),
                perm.iter()
                    .map(i64::to_string)
                    .collect::<Vec<_>>()
                    .join(", ")
            ))
        }
        Operation::Pad => {
            let pads = ints(node, "pads").unwrap_or_default();
            let rank = rank0(0);
            let mut flat = Vec::new();
            for axis in (0..rank).rev() {
                flat.push(pads[axis].to_string());
                flat.push(pads[axis + rank].to_string());
            }
            let fill = float(node, "value", 0.0);
            let fill = match graph.values[node.inputs[0].0].tensor.dtype {
                DType::Bool => if fill != 0.0 { "True" } else { "False" }.to_string(),
                DType::Int32 | DType::Int64 | DType::Int8 | DType::UInt8 => {
                    (fill as i64).to_string()
                }
                _ => python_float(fill),
            };
            assign(format!(
                "F.pad({}, ({}), value={fill})",
                input(0),
                flat.join(", ")
            ))
        }
        Operation::Where => assign(format!(
            "torch.where({}, {}, {})",
            input(0),
            input(1),
            input(2)
        )),
        Operation::Conv2D => {
            let strides = ints(node, "strides").unwrap_or_else(|| vec![1, 1]);
            let dilations = ints(node, "dilations").unwrap_or_else(|| vec![1, 1]);
            let groups = int(node, "groups").unwrap_or(1);
            let [left, right, top, bottom] = pads_2d(node);
            let bias = if node.inputs.len() > 2 {
                input(2)
            } else {
                "None".to_string()
            };
            let mut statements = Vec::new();
            let source = if left == right && top == bottom {
                input(0)
            } else {
                statements.push(format!(
                    "{out} = F.pad({}, ({left}, {right}, {top}, {bottom}))",
                    input(0)
                ));
                out.clone()
            };
            let padding = if left == right && top == bottom {
                format!("({top}, {left})")
            } else {
                "(0, 0)".to_string()
            };
            statements.push(format!(
                "{out} = F.conv2d({source}, {}, {bias}, stride=({}, {}), padding={padding}, dilation=({}, {}), groups={groups})",
                input(1),
                strides[0],
                strides[1],
                dilations[0],
                dilations[1]
            ));
            statements
        }
        Operation::MaxPool2D => {
            let kernel = ints(node, "kernel").unwrap_or_default();
            let strides = ints(node, "strides").unwrap_or_else(|| kernel.clone());
            let [left, right, top, bottom] = pads_2d(node);
            vec![
                format!(
                    "{out} = F.pad({}, ({left}, {right}, {top}, {bottom}), value=float(\"-inf\"))",
                    input(0)
                ),
                format!(
                    "{out} = F.max_pool2d({out}, ({}, {}), stride=({}, {}))",
                    kernel[0], kernel[1], strides[0], strides[1]
                ),
            ]
        }
        Operation::AveragePool2D => {
            let kernel = ints(node, "kernel").unwrap_or_default();
            let strides = ints(node, "strides").unwrap_or_else(|| kernel.clone());
            let [left, right, top, bottom] = pads_2d(node);
            let pool = format!(
                "({}, {}), stride=({}, {})",
                kernel[0], kernel[1], strides[0], strides[1]
            );
            let padded = format!("({left}, {right}, {top}, {bottom})");
            if boolean(node, "count_include_pad", false)
                || (left, right, top, bottom) == (0, 0, 0, 0)
            {
                vec![format!(
                    "{out} = F.avg_pool2d(F.pad({}, {padded}), {pool})",
                    input(0)
                )]
            } else {
                // The mean over the window elements inside the input: the
                // padded mean divided by the share of real elements.
                vec![
                    format!("{out}_count = F.avg_pool2d(F.pad(torch.ones_like({}[:1, :1]), {padded}), {pool})", input(0)),
                    format!("{out} = F.avg_pool2d(F.pad({}, {padded}), {pool})", input(0)),
                    format!("{out} = torch.where({out}_count > 0, {out} / {out}_count, torch.zeros_like({out}))"),
                ]
            }
        }
        Operation::BatchNorm2D => assign(format!(
            "F.batch_norm({}, {}, {}, weight={}, bias={}, training=False, eps={})",
            input(0),
            input(3),
            input(4),
            input(1),
            input(2),
            python_float(float(node, "epsilon", 1e-5))
        )),
        Operation::LayerNorm => {
            let normalized = ints(node, "normalized_shape").unwrap_or_default();
            let normalized: Vec<usize> = normalized.iter().map(|x| *x as usize).collect();
            let weight = if node.inputs.len() > 1 {
                input(1)
            } else {
                "None".to_string()
            };
            let bias = if node.inputs.len() > 2 {
                input(2)
            } else {
                "None".to_string()
            };
            assign(format!(
                "F.layer_norm({}, {}, {weight}, {bias}, eps={})",
                input(0),
                shape_tuple(&normalized),
                python_float(float(node, "epsilon", 1e-5))
            ))
        }
        Operation::RMSNorm => {
            let normalized = ints(node, "normalized_shape").unwrap_or_default();
            let rank = rank0(0);
            let dims: Vec<usize> = (rank - normalized.len()..rank).collect();
            let mut statements = vec![format!(
                "{out} = {x} * torch.rsqrt(torch.mean({x} * {x}, dim={}, keepdim=True) + {})",
                axes_tuple(&dims),
                python_float(float(node, "epsilon", 1e-5)),
                x = input(0)
            )];
            if node.inputs.len() > 1 {
                statements.push(format!("{out} = {out} * {}", input(1)));
            }
            statements
        }
        Operation::Softmax => {
            let axis = int(node, "axis").unwrap_or(-1);
            assign(format!("torch.softmax({}, dim={axis})", input(0)))
        }
        Operation::MaskedSoftmax => {
            let axis = int(node, "axis").unwrap_or(-1);
            let mask = python_float(float(node, "mask_value", f64::NAN));
            vec![
                format!("{out} = torch.softmax({}, dim={axis})", input(0)),
                format!(
                    "{out} = torch.where(({} == {mask}).all(dim={axis}, keepdim=True), torch.zeros_like({out}), {out})",
                    input(0)
                ),
            ]
        }
        Operation::Equal => assign(format!("torch.eq({}, {})", input(0), input(1))),
        Operation::Less => assign(format!("torch.lt({}, {})", input(0), input(1))),
        Operation::LessOrEqual => assign(format!("torch.le({}, {})", input(0), input(1))),
        Operation::Greater => assign(format!("torch.gt({}, {})", input(0), input(1))),
        Operation::GreaterOrEqual => assign(format!("torch.ge({}, {})", input(0), input(1))),
        Operation::Not => unary("torch.logical_not"),
        Operation::And => assign(format!("torch.logical_and({}, {})", input(0), input(1))),
        Operation::Or => assign(format!("torch.logical_or({}, {})", input(0), input(1))),
        Operation::Cast => {
            let dtype = &graph.values[node.outputs[0].0].tensor.dtype;
            assign(format!("{}.to({})", input(0), torch_dtype(dtype)))
        }
        Operation::Range => {
            let start = float(node, "start", 0.0);
            let delta = float(node, "delta", 1.0);
            let length = out_shape[0];
            let dtype = &graph.values[node.outputs[0].0].tensor.dtype;
            match dtype {
                DType::Float32 | DType::Float16 | DType::BFloat16 | DType::Float64 => {
                    assign(format!(
                        "(torch.arange({length}, dtype=torch.float64) * {} + {}).to({})",
                        python_float(delta),
                        python_float(start),
                        torch_dtype(dtype)
                    ))
                }
                _ => assign(format!(
                    "(torch.arange({length}, dtype=torch.int64) * {} + {}).to({})",
                    range_integer(node, "delta"),
                    range_integer(node, "start"),
                    torch_dtype(dtype)
                )),
            }
        }
        _ => unreachable!("validated by PyTorch capabilities"),
    }
}

fn range_integer(node: &Node, name: &str) -> i64 {
    match node.attributes.get(name) {
        Some(AttributeValue::Int(value)) => *value,
        Some(AttributeValue::Float(value)) => *value as i64,
        _ => unreachable!("validated range attribute"),
    }
}
