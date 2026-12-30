use std::collections::BTreeMap;
use std::fmt::Write;

use g0_ir::backends::capabilities::KNOWN_OPSET_VERSIONS;
use g0_ir::backends::{
    reject_args, Backend, BackendError, BackendOutput, Capabilities, EmitOptions,
};
use g0_ir::graph::{AttributeValue, Graph, Node, Operation, TensorData, ValueId};
use g0_ir::kernels;
use g0_ir::types::DType;
use g0_ir::weights::FileWeightResolver;
use g0_ir::{RuntimeDimension, RuntimeGraph};

const BACKEND: &str = "Core AI";

/// The Core AI profile as data: every float type, and integer and boolean
/// values in the roles [`validate`] admits; one output; no quantization;
/// constants with inline data. `MaskedSoftmax` and the Opset 5 operations
/// are not lowered yet. Runtime version 1 graphs are emitted with dynamic
/// dimensions, see [`emit_runtime`].
// links: DES-COREAI-001
// satisfies: REQ-COREAI-001
pub fn capabilities() -> Capabilities {
    let mut profile = Capabilities::new(BACKEND)
        .with_opset_versions(KNOWN_OPSET_VERSIONS)
        .with_operations(
            Operation::ALL
                .iter()
                .filter(|operation| {
                    **operation != Operation::MaskedSoftmax && operation.minimum_opset_version() < 5
                })
                .cloned(),
        )
        .with_dtypes(DType::ALL.iter().cloned());
    profile.runtime_versions = vec![1];
    profile
}

/// `g0-ir coreai`: Core AI Python authoring code.
#[derive(Clone, Copy, Debug, Default)]
pub struct CoreAiBackend;

impl Backend for CoreAiBackend {
    fn name(&self) -> &str {
        "coreai"
    }

    fn description(&self) -> &str {
        "validate and emit Core AI Python authoring code"
    }

    fn capabilities(&self) -> Capabilities {
        capabilities()
    }

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        reject_args(BACKEND, options)?;
        let graph = match &options.weights_dir {
            Some(directory) => g0_ir::backends::inline_external_weights(
                graph,
                &FileWeightResolver::new(directory),
                BACKEND,
            )?,
            None => graph.clone(),
        };
        if options.no_optimize {
            emit_unoptimized(&graph)
        } else {
            emit(&graph)
        }
        .map(BackendOutput::Text)
    }

    fn emit_runtime(
        &self,
        model: &RuntimeGraph,
        _document: &str,
        options: &EmitOptions,
    ) -> Result<BackendOutput, BackendError> {
        reject_args(BACKEND, options)?;
        let resolver = options.weights_dir.as_ref().map(FileWeightResolver::new);
        emit_runtime(model, options.no_optimize, |graph| match &resolver {
            Some(resolver) => g0_ir::backends::inline_external_weights(graph, resolver, BACKEND),
            None => Ok(graph.clone()),
        })
        .map(BackendOutput::Text)
    }
}

/// Two disjoint sets of probe extents for the runtime dimensions. A lowering
/// that reads a runtime extent writes a different literal for each set.
const PROBES: [[usize; 8]; 2] = [
    [211, 223, 227, 229, 233, 239, 241, 251],
    [307, 311, 313, 317, 331, 337, 347, 349],
];

/// Emits a runtime version 1 graph with dynamic dimensions.
///
/// The graph is specialized twice, at two disjoint sets of probe extents for
/// its runtime dimensions, and lowered with the static code path. Port
/// dimensions holding a probe extent become `-1`, and Reshape target entries
/// holding one are read from the input shape at run time. Both programs must
/// then be identical: any other place where a runtime extent reached the code,
/// such as a Slice window or an expanded shape, differs and is rejected with
/// its node, so placeholder extents never reach the authored model.
// links: DES-COREAI-005
// satisfies: REQ-COREAI-010
pub fn emit_runtime(
    model: &RuntimeGraph,
    no_optimize: bool,
    prepare: impl Fn(&Graph) -> Result<Graph, BackendError>,
) -> Result<String, BackendError> {
    let graph = model.graph();
    if !graph.state.is_empty() {
        return Err(runtime_error("stateful graphs are not supported"));
    }
    // One probe slot per declared symbol and per anonymous input extent.
    let mut symbols = BTreeMap::new();
    let mut slots = Vec::new();
    let mut used = 0;
    for dims in model.input_shapes() {
        let mut axes = Vec::new();
        for dim in dims {
            axes.push(match dim {
                RuntimeDimension::Fixed(size) => Err(*size),
                RuntimeDimension::Expression(symbol) => {
                    if !model.dimensions().contains_key(symbol) {
                        return Err(runtime_error(format!(
                            "input dimension `{symbol}` is not a declared runtime dimension"
                        )));
                    }
                    Ok(*symbols.entry(symbol.clone()).or_insert_with(|| {
                        used += 1;
                        used - 1
                    }))
                }
                RuntimeDimension::Unknown => {
                    used += 1;
                    Ok(used - 1)
                }
            });
        }
        slots.push(axes);
    }
    if used > PROBES[0].len() {
        return Err(runtime_error(format!(
            "at most {} runtime dimensions are supported",
            PROBES[0].len()
        )));
    }
    let mut programs = Vec::new();
    for probes in &PROBES {
        let shapes: Vec<Vec<usize>> = slots
            .iter()
            .map(|axes| {
                axes.iter()
                    .map(|slot| match slot {
                        Ok(slot) => probes[*slot],
                        Err(size) => *size,
                    })
                    .collect()
            })
            .collect();
        let specialized = model
            .specialize(&shapes)
            .map_err(|error| runtime_error(error.to_string()))?;
        let specialized = prepare(&specialized)?;
        let optimized;
        let lowered = if no_optimize {
            &specialized
        } else {
            specialized.validate().map_err(BackendError::from)?;
            validate_static(&specialized)?;
            optimized = g0_ir::optimizer::optimize(&specialized)?;
            &optimized
        };
        programs.push((lowered.clone(), &probes[..used]));
    }
    // A port dimension is dynamic where the two specializations differ.
    let (first, second) = (&programs[0].0, &programs[1].0);
    let ports: Vec<usize> = first
        .inputs
        .iter()
        .chain(&first.outputs)
        .map(|id| id.0)
        .collect();
    let mut dynamic = BTreeMap::new();
    for &id in &ports {
        let (a, b) = (
            &first.values[id].tensor.shape,
            &second.values.get(id).map(|v| &v.tensor.shape),
        );
        match b {
            Some(b) if a.len() == b.len() => {
                dynamic.insert(
                    id,
                    a.iter()
                        .zip(b.iter())
                        .map(|(x, y)| x != y)
                        .collect::<Vec<_>>(),
                );
            }
            _ => return Err(runtime_error("the lowering depends on runtime extents")),
        }
    }
    let codes = programs
        .iter()
        .map(|(graph, probes)| {
            emit_lowered(
                graph,
                &Dynamic {
                    probes,
                    ports: &dynamic,
                },
            )
        })
        .collect::<Result<Vec<_>, _>>()?;
    // Report the first differing node line; a differing port alone is named
    // as such.
    let differing: Vec<&str> = codes[0]
        .lines()
        .zip(codes[1].lines())
        .filter(|(a, b)| a != b)
        .map(|(a, _)| a)
        .collect();
    if let Some(line) = differing.iter().find(|line| !line.contains("TensorSpec(")) {
        return Err(runtime_extent(&programs[0].0, line));
    }
    if !differing.is_empty() || codes[0].lines().count() != codes[1].lines().count() {
        return Err(runtime_error("the lowering depends on runtime extents"));
    }
    Ok(codes.into_iter().next().expect("two programs"))
}

/// Probe extents and dynamic port dimensions of one runtime lowering.
struct Dynamic<'a> {
    probes: &'a [usize],
    ports: &'a BTreeMap<usize, Vec<bool>>,
}

fn runtime_error(message: impl Into<String>) -> BackendError {
    BackendError::Other {
        backend: BACKEND.into(),
        message: format!("runtime graph: {}", message.into()),
    }
}

/// Names the node that wrote the first line differing between both probes.
fn runtime_extent(graph: &Graph, line: &str) -> BackendError {
    let variable = line
        .trim_start()
        .split([' ', '_', '='])
        .next()
        .unwrap_or("");
    let node = variable
        .strip_prefix('v')
        .and_then(|id| id.parse::<usize>().ok())
        .and_then(|id| graph.values.get(id))
        .and_then(|value| value.producer)
        .map(|id| &graph.nodes[id.0]);
    match node {
        Some(node) => BackendError::ProfileViolation {
            backend: BACKEND.into(),
            node: node.id,
            reason: format!(
                "{:?} needs runtime extents, which a runtime graph cannot provide to Core AI",
                node.operation
            ),
        },
        None => runtime_error("a port or lowering depends on runtime extents"),
    }
}

/// Validates the first, static Core AI deployment profile: [`capabilities`]
/// plus the rules a profile cannot express (integer and boolean value roles,
/// `Slice` windows, the `Softmax` axis).
// links: DES-CAP-003
// satisfies: REQ-CAP-009
// links: DES-COREAI-001
// satisfies: REQ-COREAI-001
pub fn validate(graph: &Graph) -> Result<(), BackendError> {
    graph.validate().map_err(BackendError::from)?;
    validate_static(graph)?;
    capabilities().check_validated(graph)?;

    for value in &graph.values {
        let float = matches!(
            value.tensor.dtype,
            DType::Float16 | DType::BFloat16 | DType::Float32
        );
        if !float && !is_supported_non_float(graph, value.id) {
            return Err(BackendError::UnsupportedDType {
                backend: BACKEND.into(),
                value: value.id,
                dtype: value.tensor.dtype.clone(),
            });
        }
    }

    for node in &graph.nodes {
        if node.operation == Operation::Gather
            && graph.values[node.inputs[1].0].tensor.dtype != DType::Int32
        {
            return Err(BackendError::ProfileViolation {
                backend: BACKEND.into(),
                node: node.id,
                reason: "Gather indices must be int32".into(),
            });
        }
        if node.operation == Operation::Slice && slice_window(graph, node).is_none() {
            // Core AI cannot express an exclusive end before index 0, which a
            // negative-step slice reaching the first element would need.
            return Err(BackendError::UnsupportedOperation {
                backend: BACKEND.into(),
                node: node.id,
                operation: node.operation.clone(),
            });
        }
        if node.operation == Operation::Softmax {
            let rank = graph.values[node.inputs[0].0].tensor.shape.len();
            let axis = match node.attributes.get("axis") {
                None => -1,
                Some(AttributeValue::Int(axis)) => *axis,
                Some(_) => {
                    return Err(BackendError::UnsupportedSoftmaxAxis {
                        backend: BACKEND.into(),
                        node: node.id,
                    })
                }
            };
            if rank == 0 || axis < -(rank as i64) || axis >= rank as i64 {
                return Err(BackendError::UnsupportedSoftmaxAxis {
                    backend: BACKEND.into(),
                    node: node.id,
                });
            }
        }
    }

    Ok(())
}

/// Emits a Python 3.13 Core AI authoring script for the static deployment profile.
// links: DES-COREAI-002
// satisfies: REQ-COREAI-002
// satisfies: REQ-COREAI-004
pub fn emit(graph: &Graph) -> Result<String, BackendError> {
    graph.validate().map_err(BackendError::from)?;
    validate_static(graph)?;
    let optimized = g0_ir::optimizer::optimize(graph)?;
    emit_unoptimized(&optimized)
}

fn validate_static(graph: &Graph) -> Result<(), BackendError> {
    if !graph.state.is_empty() {
        return Err(BackendError::Other {
            backend: BACKEND.into(),
            message: "stateful graphs are not supported".into(),
        });
    }
    Ok(())
}

/// Like [`emit`], but resolves external FP32 constants through `resolver` and
/// embeds their data into the generated Python.
// links: DES-COREAI-002
// satisfies: REQ-COREAI-003
pub fn emit_with_resolver<R: g0_ir::weights::WeightResolver>(
    graph: &Graph,
    resolver: &R,
) -> Result<String, BackendError> {
    emit(&g0_ir::backends::inline_external_weights(
        graph, resolver, BACKEND,
    )?)
}

/// Emits Core AI code without applying G0-IR or backend lowering passes.
// links: DES-COREAI-002
// satisfies: REQ-COREAI-002
// satisfies: REQ-COREAI-003
pub fn emit_unoptimized(graph: &Graph) -> Result<String, BackendError> {
    emit_lowered(
        graph,
        &Dynamic {
            probes: &[],
            ports: &BTreeMap::new(),
        },
    )
}

/// Writes the authoring code. Port dimensions and Reshape target entries
/// equal to one of the `dynamic` probe extents are written as runtime
/// dimensions; an empty slice gives the static program.
fn emit_lowered(graph: &Graph, dynamic: &Dynamic) -> Result<String, BackendError> {
    validate(graph)?;

    let entrypoint = sanitize_identifier(&graph.name);
    let output = graph.outputs[0];
    let output_value = &graph.values[output.0];
    let mut code = String::new();

    code.push_str("# Generated by G0-IR Core AI backend.\n");
    code.push_str("# Requires Python 3.13 and coreai-core==1.0.0b2.\n");
    code.push_str("import argparse\n");
    code.push_str("from pathlib import Path\n");
    code.push_str("from typing import Annotated\n\n");
    code.push_str("import ml_dtypes\n");
    code.push_str("import numpy as np\n");
    code.push_str("from coreai.authoring import AIProgram, Module, TensorSpec\n");
    code.push_str("from coreai._compiler.dialects import coreai\n");
    code.push_str("from coreai._compiler.ir import Value\n\n");
    writeln!(code, "ENTRYPOINT = {}", python_string(&entrypoint)).expect("write to string");
    code.push('\n');
    code.push_str("def build_program() -> AIProgram:\n");
    code.push_str("    module = Module.create()\n");
    code.push_str("    with module:\n");
    writeln!(code, "        @coreai.graph(provided_name=ENTRYPOINT)").expect("write to string");
    code.push_str("        def g0_ir_entrypoint(\n");
    for input in &graph.inputs {
        let value = &graph.values[input.0];
        writeln!(
            code,
            "            {}: Annotated[Value, TensorSpec({}, {}, name={})],",
            input_variable(graph, *input),
            port_shape(&value.tensor.shape, dynamic.ports.get(&input.0)),
            numpy_dtype(&value.tensor.dtype),
            python_string(value.name.as_deref().unwrap_or("input")),
        )
        .expect("write to string");
    }
    writeln!(
        code,
        "        ) -> Annotated[Value, TensorSpec({}, {}, name={})]:",
        port_shape(&output_value.tensor.shape, dynamic.ports.get(&output.0)),
        numpy_dtype(&output_value.tensor.dtype),
        python_string(output_value.name.as_deref().unwrap_or("output")),
    )
    .expect("write to string");

    for node in &graph.nodes {
        let output = node.outputs[0];
        let output_name = value_variable(output);
        match node.operation {
            Operation::Input => {}
            Operation::MaskedSoftmax => unreachable!("rejected by Core AI validation"),
            Operation::Constant => {
                let tensor = &graph.values[output.0].tensor;
                let (literal, dtype) = match graph.values[output.0].data.as_ref() {
                    Some(TensorData::Float32(values)) => (f32_array_literal(values), "np.float32"),
                    Some(TensorData::Int64(values)) => (
                        format!(
                            "[{}]",
                            values
                                .iter()
                                .map(i64::to_string)
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        numpy_dtype(&tensor.dtype),
                    ),
                    Some(TensorData::Bool(values)) => (
                        format!(
                            "[{}]",
                            values
                                .iter()
                                .map(|value| if *value { "True" } else { "False" })
                                .collect::<Vec<_>>()
                                .join(", ")
                        ),
                        "np.bool_",
                    ),
                    _ => unreachable!("validated Core AI constant"),
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.constant(np.array({literal}, dtype={dtype}).reshape({}))",
                    shape_literal(&tensor.shape),
                )
                .expect("write to string");
            }
            Operation::Gather => {
                gather_lines(&mut code, graph, node, &output_name);
            }
            Operation::Where => {
                writeln!(
                    code,
                    "            {output_name} = coreai.broadcasting_where({}, {}, {})",
                    value_reference(graph, node.inputs[0]),
                    value_reference(graph, node.inputs[1]),
                    value_reference(graph, node.inputs[2]),
                )
                .expect("write to string");
            }
            Operation::Add => {
                writeln!(
                    code,
                    "            {output_name} = coreai.broadcasting_add({}, {})",
                    value_reference(graph, node.inputs[0]),
                    value_reference(graph, node.inputs[1]),
                )
                .expect("write to string");
            }
            Operation::MatMul => {
                let batched = graph.values[node.inputs[0].0].tensor.shape.len() > 2
                    || graph.values[node.inputs[1].0].tensor.shape.len() > 2;
                let function = if batched {
                    "broadcasting_batch_matmul"
                } else {
                    "batch_matmul"
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.{function}({}, {})",
                    value_reference(graph, node.inputs[0]),
                    value_reference(graph, node.inputs[1]),
                )
                .expect("write to string");
            }
            Operation::ReLU => {
                writeln!(
                    code,
                    "            {output_name} = coreai.relu({})",
                    value_reference(graph, node.inputs[0]),
                )
                .expect("write to string");
            }
            Operation::Sigmoid => {
                writeln!(
                    code,
                    "            {output_name} = coreai.sigmoid({})",
                    value_reference(graph, node.inputs[0]),
                )
                .expect("write to string");
            }
            Operation::Tanh => {
                writeln!(
                    code,
                    "            {output_name} = coreai.tanh({})",
                    value_reference(graph, node.inputs[0]),
                )
                .expect("write to string");
            }
            Operation::Softmax => {
                let axis = match node.attributes.get("axis") {
                    None => -1,
                    Some(AttributeValue::Int(axis)) => *axis,
                    Some(_) => unreachable!("validated Core AI softmax axis"),
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.softmax({}, np.array({axis}, dtype=np.int32))",
                    value_reference(graph, node.inputs[0]),
                )
                .expect("write to string");
            }
            Operation::Reshape => {
                let shape = match node.attributes.get("shape") {
                    Some(AttributeValue::Ints(shape)) => shape,
                    _ => unreachable!("validated Core AI reshape shape"),
                };
                let input_shape = &graph.values[node.inputs[0].0].tensor.shape;
                let copied = |extent: i64| {
                    usize::try_from(extent)
                        .ok()
                        .filter(|extent| dynamic.probes.contains(extent))
                        .and_then(|extent| input_shape.iter().position(|d| *d == extent))
                };
                if shape.iter().any(|extent| copied(*extent).is_some()) {
                    // Runtime extents come from the input shape; literal runs
                    // are uint32, the element type of `get_shape`.
                    let input = value_reference(graph, node.inputs[0]);
                    let mut pieces = Vec::new();
                    let mut literal = Vec::new();
                    for &extent in shape {
                        match copied(extent) {
                            Some(axis) => {
                                if !literal.is_empty() {
                                    pieces.push(format!(
                                        "np.array([{}], dtype=np.uint32)",
                                        std::mem::take(&mut literal).join(", ")
                                    ));
                                }
                                pieces.push(format!(
                                    "coreai.slice_(coreai.get_shape({input}), np.array([{axis}], dtype=np.int32), np.array([{}], dtype=np.int32), np.array([1], dtype=np.int32))",
                                    axis + 1
                                ));
                            }
                            None => literal.push(extent.to_string()),
                        }
                    }
                    if !literal.is_empty() {
                        pieces.push(format!(
                            "np.array([{}], dtype=np.uint32)",
                            literal.join(", ")
                        ));
                    }
                    writeln!(
                        code,
                        "            {output_name} = coreai.reshape({input}, coreai.concat(np.array(0, dtype=np.int32), [{}]))",
                        pieces.join(", "),
                    )
                    .expect("write to string");
                } else {
                    let shape_str = shape
                        .iter()
                        .map(|d| d.to_string())
                        .collect::<Vec<_>>()
                        .join(", ");
                    writeln!(
                        code,
                        "            {output_name} = coreai.reshape({}, np.array([{shape_str}], dtype=np.int32))",
                        value_reference(graph, node.inputs[0]),
                    )
                    .expect("write to string");
                }
            }
            Operation::Transpose => {
                let perm = match node.attributes.get("perm") {
                    Some(AttributeValue::Ints(perm)) => perm,
                    _ => unreachable!("validated Core AI transpose perm"),
                };
                let perm_str = perm
                    .iter()
                    .map(|p| p.to_string())
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(
                    code,
                    "            {output_name} = coreai.transpose({}, np.array([{perm_str}], dtype=np.uint32))",
                    value_reference(graph, node.inputs[0]),
                )
                .expect("write to string");
            }
            Operation::Sub | Operation::Mul | Operation::Div => {
                let function = match node.operation {
                    Operation::Sub => "broadcasting_sub",
                    Operation::Mul => "broadcasting_mul",
                    _ => "broadcasting_divide",
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.{function}({}, {})",
                    value_reference(graph, node.inputs[0]),
                    value_reference(graph, node.inputs[1]),
                )
                .expect("write to string");
            }
            Operation::Neg => {
                writeln!(
                    code,
                    "            {output_name} = coreai.broadcasting_mul({}, {})",
                    value_reference(graph, node.inputs[0]),
                    scalar(-1.0, &graph.values[output.0].tensor.dtype),
                )
                .expect("write to string");
            }
            Operation::Exp
            | Operation::Sqrt
            | Operation::SiLU
            | Operation::Erf
            | Operation::Log
            | Operation::Not => {
                let function = match node.operation {
                    Operation::Exp => "exp",
                    Operation::Sqrt => "sqrt",
                    Operation::Erf => "erf",
                    Operation::Log => "log",
                    Operation::Not => "not_",
                    _ => "silu",
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.{function}({})",
                    value_reference(graph, node.inputs[0]),
                )
                .expect("write to string");
            }
            Operation::GELU => {
                let approximate = match node.attributes.get("approximate") {
                    Some(AttributeValue::String(mode)) if mode == "none" => "none",
                    _ => "tanh",
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.gelu({}, approximate=\"{approximate}\")",
                    value_reference(graph, node.inputs[0]),
                )
                .expect("write to string");
            }
            Operation::Equal
            | Operation::Less
            | Operation::LessOrEqual
            | Operation::Greater
            | Operation::GreaterOrEqual
            | Operation::And
            | Operation::Or => {
                let left = value_reference(graph, node.inputs[0]);
                let right = value_reference(graph, node.inputs[1]);
                // Core AI offers `greater` and `equal`; the other comparisons
                // swap operands or combine them, which keeps NaN comparisons
                // false.
                let expression = match node.operation {
                    Operation::Equal => format!("coreai.broadcasting_equal({left}, {right})"),
                    Operation::Greater => format!("coreai.broadcasting_greater({left}, {right})"),
                    Operation::Less => format!("coreai.broadcasting_greater({right}, {left})"),
                    Operation::GreaterOrEqual => format!(
                        "coreai.broadcasting_or(coreai.broadcasting_greater({left}, {right}), coreai.broadcasting_equal({left}, {right}))"
                    ),
                    Operation::LessOrEqual => format!(
                        "coreai.broadcasting_or(coreai.broadcasting_greater({right}, {left}), coreai.broadcasting_equal({left}, {right}))"
                    ),
                    Operation::And => format!("coreai.broadcasting_and({left}, {right})"),
                    _ => format!("coreai.broadcasting_or({left}, {right})"),
                };
                writeln!(code, "            {output_name} = {expression}")
                    .expect("write to string");
            }
            Operation::Cast => {
                writeln!(
                    code,
                    "            {output_name} = coreai.cast({}, {})",
                    value_reference(graph, node.inputs[0]),
                    numpy_dtype(&graph.values[output.0].tensor.dtype),
                )
                .expect("write to string");
            }
            Operation::Range => {
                let number = |name: &str| match node.attributes.get(name) {
                    Some(AttributeValue::Int(value)) => *value as f64,
                    Some(AttributeValue::Float(value)) => *value,
                    _ => unreachable!("validated range attribute"),
                };
                let tensor = &graph.values[output.0].tensor;
                let literal = if tensor.dtype == DType::Float32 {
                    f32_array_literal(&kernels::range_float::<f32>(
                        number("start"),
                        number("delta"),
                        tensor.shape[0],
                    ))
                } else {
                    let integer = |name: &str| match node.attributes.get(name) {
                        Some(AttributeValue::Int(value)) => *value,
                        Some(AttributeValue::Float(value)) => *value as i64,
                        _ => unreachable!("validated range attribute"),
                    };
                    format!(
                        "{:?}",
                        kernels::range_i64(integer("start"), integer("delta"), tensor.shape[0])
                    )
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.constant(np.array({literal}, dtype={}))",
                    numpy_dtype(&tensor.dtype),
                )
                .expect("write to string");
            }
            Operation::ReduceMean | Operation::ReduceSum | Operation::ReduceMax => {
                let input = node.inputs[0];
                let rank = graph.values[input.0].tensor.shape.len();
                let axes = normalized_axes(node, "axes", rank);
                let function = match node.operation {
                    Operation::ReduceMean => "reduce_mean",
                    Operation::ReduceSum => "reduce_sum",
                    _ => "reduce_max",
                };
                // Core AI always keeps reduced dimensions; drop them afterwards
                // when the G0-IR node asks for keepdims = false.
                let keepdims = !matches!(
                    node.attributes.get("keepdims"),
                    Some(AttributeValue::Bool(false))
                );
                let reduced = if keepdims {
                    output_name.clone()
                } else {
                    format!("{output_name}_kept")
                };
                writeln!(
                    code,
                    "            {reduced} = coreai.{function}({}, {})",
                    value_reference(graph, input),
                    int_array(&axes),
                )
                .expect("write to string");
                if !keepdims {
                    writeln!(
                        code,
                        "            {output_name} = coreai.shrink_dims({reduced}, {})",
                        int_array(&axes),
                    )
                    .expect("write to string");
                }
            }
            Operation::Concat => {
                let rank = graph.values[output.0].tensor.shape.len();
                let axis = normalized_axis(node, "axis", rank);
                let inputs = node
                    .inputs
                    .iter()
                    .map(|input| value_reference(graph, *input))
                    .collect::<Vec<_>>()
                    .join(", ");
                writeln!(
                    code,
                    "            {output_name} = coreai.concat(np.array({axis}, dtype=np.int32), [{inputs}])",
                )
                .expect("write to string");
            }
            Operation::Slice => {
                let window = slice_window(graph, node).expect("validated Core AI slice");
                let starts = window.iter().map(|w| w.0).collect::<Vec<_>>();
                let ends = window.iter().map(|w| w.1).collect::<Vec<_>>();
                let steps = window.iter().map(|w| w.2).collect::<Vec<_>>();
                writeln!(
                    code,
                    "            {output_name} = coreai.slice_({}, {}, {}, {})",
                    value_reference(graph, node.inputs[0]),
                    int_array(&starts),
                    int_array(&ends),
                    int_array(&steps),
                )
                .expect("write to string");
            }
            Operation::Expand => {
                writeln!(
                    code,
                    "            {output_name} = coreai.broadcast_to({}, {})",
                    value_reference(graph, node.inputs[0]),
                    int_array(&to_i64(&graph.values[output.0].tensor.shape)),
                )
                .expect("write to string");
            }
            Operation::Squeeze | Operation::Unsqueeze => {
                let input_rank = graph.values[node.inputs[0].0].tensor.shape.len();
                let output_rank = graph.values[output.0].tensor.shape.len();
                let (function, rank) = if node.operation == Operation::Squeeze {
                    ("shrink_dims", input_rank)
                } else {
                    ("expand_dims", output_rank)
                };
                writeln!(
                    code,
                    "            {output_name} = coreai.{function}({}, {})",
                    value_reference(graph, node.inputs[0]),
                    int_array(&normalized_axes(node, "axes", rank)),
                )
                .expect("write to string");
            }
            Operation::Pad => {
                let input = node.inputs[0];
                let shape = &graph.values[input.0].tensor.shape;
                let rank = shape.len();
                let pads = attribute_ints(node, "pads");
                let value = match node.attributes.get("value") {
                    Some(AttributeValue::Float(value)) => *value,
                    Some(AttributeValue::Int(value)) => *value as f64,
                    _ => 0.0,
                };
                let before = pads[..rank]
                    .iter()
                    .map(|pad| *pad as usize)
                    .collect::<Vec<_>>();
                let after = pads[rank..]
                    .iter()
                    .map(|pad| *pad as usize)
                    .collect::<Vec<_>>();
                pad_lines(
                    &mut code,
                    &output_name,
                    &output_name,
                    &value_reference(graph, input),
                    shape,
                    &before,
                    &after,
                    value,
                    &graph.values[output.0].tensor.dtype,
                );
            }
            Operation::Conv2D => {
                let input = node.inputs[0];
                let weights = node.inputs[1];
                let input_shape = &graph.values[input.0].tensor.shape;
                let weights_shape = &graph.values[weights.0].tensor.shape;
                let dtype = &graph.values[output.0].tensor.dtype;
                let strides = attribute_ints_or(node, "strides", &[1, 1]);
                let pads = attribute_ints_or(node, "pads", &[0, 0, 0, 0]);
                let dilations = attribute_ints_or(node, "dilations", &[1, 1]);
                let groups = attribute_ints_or(node, "groups", &[1])[0];
                let padded = spatial_padding(
                    &mut code,
                    &output_name,
                    value_reference(graph, input),
                    input_shape,
                    &pads,
                    0.0,
                    dtype,
                );
                let convolved = if node.inputs.len() == 3 {
                    format!("{output_name}_conv")
                } else {
                    output_name.clone()
                };
                writeln!(
                    code,
                    "            {convolved} = coreai.conv2d({padded}, {}, {}, {}, np.array({groups}, dtype=np.int32))",
                    value_reference(graph, weights),
                    int_array(&strides),
                    int_array(&dilations),
                )
                .expect("write to string");
                if node.inputs.len() == 3 {
                    writeln!(
                        code,
                        "            {output_name}_bias = coreai.reshape({}, np.array([1, {}, 1, 1], dtype=np.int32))",
                        value_reference(graph, node.inputs[2]),
                        weights_shape[0],
                    )
                    .expect("write to string");
                    writeln!(
                        code,
                        "            {output_name} = coreai.broadcasting_add({convolved}, {output_name}_bias)",
                    )
                    .expect("write to string");
                }
            }
            Operation::MaxPool2D => {
                let input = node.inputs[0];
                let input_shape = &graph.values[input.0].tensor.shape;
                let output_shape = &graph.values[output.0].tensor.shape;
                let dtype = &graph.values[output.0].tensor.dtype;
                let kernel = attribute_ints_or(node, "kernel", &[0, 0]);
                let strides = attribute_ints_or(node, "strides", &kernel);
                let pads = attribute_ints_or(node, "pads", &[0, 0, 0, 0]);
                // Padded positions must never win, so pad with the lowest
                // finite value, then take the maximum over strided windows
                // (Core AI's max-pool op cannot be persisted in this release).
                let padded = spatial_padding(
                    &mut code,
                    &output_name,
                    value_reference(graph, input),
                    input_shape,
                    &pads,
                    f32::MIN as f64,
                    dtype,
                );
                let mut accumulator = String::new();
                for kernel_y in 0..kernel[0] {
                    for kernel_x in 0..kernel[1] {
                        let window = format!("{output_name}_w{kernel_y}_{kernel_x}");
                        let starts = [0, 0, kernel_y, kernel_x];
                        let ends = [
                            output_shape[0] as i64,
                            output_shape[1] as i64,
                            kernel_y + (output_shape[2] as i64 - 1) * strides[0] + 1,
                            kernel_x + (output_shape[3] as i64 - 1) * strides[1] + 1,
                        ];
                        writeln!(
                            code,
                            "            {window} = coreai.slice_({padded}, {}, {}, {})",
                            int_array(&starts),
                            int_array(&ends),
                            int_array(&[1, 1, strides[0], strides[1]]),
                        )
                        .expect("write to string");
                        accumulator = if accumulator.is_empty() {
                            window
                        } else {
                            let next = format!("{output_name}_m{kernel_y}_{kernel_x}");
                            writeln!(
                                code,
                                "            {next} = coreai.broadcasting_maximum({accumulator}, {window})",
                            )
                            .expect("write to string");
                            next
                        };
                    }
                }
                writeln!(code, "            {output_name} = {accumulator}")
                    .expect("write to string");
            }
            Operation::AveragePool2D => {
                let input = node.inputs[0];
                let input_shape = &graph.values[input.0].tensor.shape;
                let output_shape = &graph.values[output.0].tensor.shape;
                let dtype = &graph.values[output.0].tensor.dtype;
                let kernel = attribute_ints_or(node, "kernel", &[0, 0]);
                let strides = attribute_ints_or(node, "strides", &kernel);
                let pads = attribute_ints_or(node, "pads", &[0, 0, 0, 0]);
                let include_pad = matches!(
                    node.attributes.get("count_include_pad"),
                    Some(AttributeValue::Bool(true))
                );
                // Window sums are a depthwise convolution with all-ones
                // weights; a constant divisor restores the average, counting
                // padded positions only when `count_include_pad` is set.
                let padded = spatial_padding(
                    &mut code,
                    &output_name,
                    value_reference(graph, input),
                    input_shape,
                    &pads,
                    0.0,
                    dtype,
                );
                let channels = input_shape[1];
                let ones = vec![1.0f32; channels * (kernel[0] * kernel[1]) as usize];
                writeln!(
                    code,
                    "            {output_name}_sum = coreai.conv2d({padded}, coreai.constant(np.array({}, dtype={}).reshape([{channels}, 1, {}, {}])), {}, np.array([1, 1], dtype=np.int32), np.array({channels}, dtype=np.int32))",
                    f32_array_literal(&ones),
                    numpy_dtype(dtype),
                    kernel[0],
                    kernel[1],
                    int_array(&strides),
                )
                .expect("write to string");
                let divisors = average_divisors(
                    input_shape,
                    output_shape,
                    &kernel,
                    &strides,
                    &pads,
                    include_pad,
                );
                writeln!(
                    code,
                    "            {output_name} = coreai.broadcasting_divide({output_name}_sum, coreai.constant(np.array({}, dtype={}).reshape([1, 1, {}, {}])))",
                    f32_array_literal(&divisors),
                    numpy_dtype(dtype),
                    output_shape[2],
                    output_shape[3],
                )
                .expect("write to string");
            }
            Operation::BatchNorm2D => {
                let input = node.inputs[0];
                let channels = graph.values[input.0].tensor.shape[1];
                let dtype = &graph.values[output.0].tensor.dtype;
                let epsilon = float_attribute(node, "epsilon", 1e-5);
                let parameters = ["scale", "bias", "mean", "variance"];
                for (name, parameter) in parameters.iter().zip(&node.inputs[1..]) {
                    writeln!(
                        code,
                        "            {output_name}_{name} = coreai.reshape({}, np.array([1, {channels}, 1, 1], dtype=np.int32))",
                        value_reference(graph, *parameter),
                    )
                    .expect("write to string");
                }
                writeln!(
                    code,
                    "            {output_name}_centered = coreai.broadcasting_sub({}, {output_name}_mean)",
                    value_reference(graph, input),
                )
                .expect("write to string");
                writeln!(
                    code,
                    "            {output_name}_inverse = coreai.rsqrt(coreai.broadcasting_add({output_name}_variance, {}))",
                    scalar(epsilon, dtype),
                )
                .expect("write to string");
                writeln!(
                    code,
                    "            {output_name}_scaled = coreai.broadcasting_mul(coreai.broadcasting_mul({output_name}_centered, {output_name}_inverse), {output_name}_scale)",
                )
                .expect("write to string");
                writeln!(
                    code,
                    "            {output_name} = coreai.broadcasting_add({output_name}_scaled, {output_name}_bias)",
                )
                .expect("write to string");
            }
            Operation::LayerNorm | Operation::RMSNorm => {
                let input = node.inputs[0];
                let rank = graph.values[input.0].tensor.shape.len();
                let normalized = attribute_ints(node, "normalized_shape").len();
                let axes = ((rank - normalized)..rank)
                    .map(|axis| axis as i64)
                    .collect::<Vec<_>>();
                let dtype = &graph.values[output.0].tensor.dtype;
                let epsilon = scalar(float_attribute(node, "epsilon", 1e-5), dtype);
                let source = value_reference(graph, input);
                let centered = if node.operation == Operation::LayerNorm {
                    writeln!(
                        code,
                        "            {output_name}_mean = coreai.reduce_mean({source}, {})",
                        int_array(&axes),
                    )
                    .expect("write to string");
                    writeln!(
                        code,
                        "            {output_name}_centered = coreai.broadcasting_sub({source}, {output_name}_mean)",
                    )
                    .expect("write to string");
                    format!("{output_name}_centered")
                } else {
                    source
                };
                writeln!(
                    code,
                    "            {output_name}_moment = coreai.reduce_mean(coreai.broadcasting_mul({centered}, {centered}), {})",
                    int_array(&axes),
                )
                .expect("write to string");
                writeln!(
                    code,
                    "            {output_name}_inverse = coreai.rsqrt(coreai.broadcasting_add({output_name}_moment, {epsilon}))",
                )
                .expect("write to string");
                let mut result = format!("{output_name}_normalized");
                writeln!(
                    code,
                    "            {result} = coreai.broadcasting_mul({centered}, {output_name}_inverse)",
                )
                .expect("write to string");
                if let Some(scale) = node.inputs.get(1) {
                    writeln!(
                        code,
                        "            {output_name}_scaled = coreai.broadcasting_mul({result}, {})",
                        value_reference(graph, *scale),
                    )
                    .expect("write to string");
                    result = format!("{output_name}_scaled");
                }
                if let Some(bias) = node.inputs.get(2) {
                    writeln!(
                        code,
                        "            {output_name}_biased = coreai.broadcasting_add({result}, {})",
                        value_reference(graph, *bias),
                    )
                    .expect("write to string");
                    result = format!("{output_name}_biased");
                }
                writeln!(code, "            {output_name} = {result}").expect("write to string");
            }
            _ => unreachable!("validated by Core AI capabilities"),
        }
    }
    writeln!(
        code,
        "            return {}",
        value_reference(graph, output)
    )
    .expect("write to string");
    code.push_str("    return AIProgram(module)\n\n");
    code.push_str("def main() -> None:\n");
    code.push_str("    parser = argparse.ArgumentParser()\n");
    code.push_str("    parser.add_argument(\"output\", type=Path)\n");
    code.push_str("    args = parser.parse_args()\n");
    code.push_str("    build_program().save_asset(args.output)\n\n");
    code.push_str("if __name__ == \"__main__\":\n");
    code.push_str("    main()\n");
    Ok(code)
}

/// Integer and boolean values must come from inputs, constants, `Cast`,
/// `Range`, comparisons, or logical operations, and may only feed `Gather`
/// indices, `Where` conditions, comparisons, logical operations, `Cast`, or
/// graph outputs. `bool` values may also pass through `Reshape`, `Squeeze`,
/// `Unsqueeze`, `Expand`, and `Transpose`. Core AI's beta runtime aborts on
/// other integer and boolean kernels (for example `int64` multiplication on
/// the GPU and `bool` slicing on the Neural Engine), so the profile admits
/// only the roles verified end to end.
fn is_supported_non_float(graph: &Graph, value: ValueId) -> bool {
    let dtype = &graph.values[value.0].tensor.dtype;
    if !matches!(dtype, DType::Int32 | DType::Int64 | DType::Bool) {
        return false;
    }
    let bool_reshaping = |operation: &Operation| {
        *dtype == DType::Bool
            && matches!(
                operation,
                Operation::Reshape
                    | Operation::Squeeze
                    | Operation::Unsqueeze
                    | Operation::Expand
                    | Operation::Transpose
            )
    };
    let selector_source = |operation: &Operation| {
        bool_reshaping(operation)
            || operation.is_comparison()
            || matches!(
                operation,
                Operation::Input
                    | Operation::Constant
                    | Operation::Cast
                    | Operation::Range
                    | Operation::Not
                    | Operation::And
                    | Operation::Or
            )
    };
    let produced_by_supported = graph.values[value.0]
        .producer
        .is_some_and(|producer| selector_source(&graph.nodes[producer.0].operation));
    produced_by_supported
        && graph.nodes.iter().all(|node| {
            node.inputs
                .iter()
                .enumerate()
                .filter(|(_, input)| **input == value)
                .all(|(position, _)| match node.operation {
                    Operation::Gather => position == 1,
                    Operation::Where => position == 0 && *dtype == DType::Bool,
                    Operation::Not | Operation::And | Operation::Or | Operation::Cast => true,
                    ref operation => operation.is_comparison() || bool_reshaping(operation),
                })
        })
}

/// Lowers `Gather` (NumPy `take`) to Core AI's `gather_nd`.
///
/// Negative indices are wrapped; indices must be `int32` (the only
/// index type the beta runtime persists for `gather_nd`), and the gathered
/// axis is moved to the front and back with transposes when it is not 0.
fn gather_lines(code: &mut String, graph: &Graph, node: &Node, output_name: &str) {
    let data = node.inputs[0];
    let indices = node.inputs[1];
    let data_shape = &graph.values[data.0].tensor.shape;
    let indices_tensor = &graph.values[indices.0].tensor;
    let rank = data_shape.len();
    let axis = normalized_axis(node, "axis", rank) as usize;
    let index_dtype = numpy_dtype(&indices_tensor.dtype);

    let mut source = value_reference(graph, data);
    if axis != 0 {
        let perm = std::iter::once(axis)
            .chain((0..rank).filter(|dimension| *dimension != axis))
            .map(|dimension| dimension as i64)
            .collect::<Vec<_>>();
        writeln!(
            code,
            "            {output_name}_data = coreai.transpose({source}, np.array({perm:?}, dtype=np.uint32))",
        )
        .expect("write to string");
        source = format!("{output_name}_data");
    }
    let indices_name = value_reference(graph, indices);
    writeln!(
        code,
        "            {output_name}_wrapped = coreai.broadcasting_where(coreai.broadcasting_greater(np.array(0, dtype={index_dtype}), {indices_name}), coreai.broadcasting_add({indices_name}, np.array({}, dtype={index_dtype})), {indices_name})",
        data_shape[axis],
    )
    .expect("write to string");
    let mut index_shape = indices_tensor.shape.clone();
    index_shape.push(1);
    writeln!(
        code,
        "            {output_name}_index = coreai.reshape(coreai.cast({output_name}_wrapped, np.int32), {})",
        int_array(&to_i64(&index_shape)),
    )
    .expect("write to string");
    let gathered = if axis == 0 {
        output_name.to_string()
    } else {
        format!("{output_name}_gathered")
    };
    writeln!(
        code,
        "            {gathered} = coreai.gather_nd({source}, {output_name}_index)",
    )
    .expect("write to string");
    if axis != 0 {
        // The result is [indices..., data[:axis]..., data[axis+1:]...];
        // move the leading data dimensions back in front of the indices.
        let index_rank = indices_tensor.shape.len();
        let perm = (index_rank..index_rank + axis)
            .chain(0..index_rank)
            .chain(index_rank + axis..index_rank + rank - 1)
            .map(|dimension| dimension as i64)
            .collect::<Vec<_>>();
        writeln!(
            code,
            "            {output_name} = coreai.transpose({gathered}, np.array({perm:?}, dtype=np.uint32))",
        )
        .expect("write to string");
    }
}

fn to_i64(values: &[usize]) -> Vec<i64> {
    values.iter().map(|value| *value as i64).collect()
}

fn int_array(values: &[i64]) -> String {
    format!(
        "np.array([{}], dtype=np.int32)",
        values
            .iter()
            .map(i64::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn scalar(value: f64, dtype: &DType) -> String {
    format!("np.array({value:?}, dtype={})", numpy_dtype(dtype))
}

fn attribute_ints(node: &Node, name: &str) -> Vec<i64> {
    match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => values.clone(),
        _ => unreachable!("validated Core AI attribute {name}"),
    }
}

fn attribute_ints_or(node: &Node, name: &str, default: &[i64]) -> Vec<i64> {
    match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => values.clone(),
        Some(AttributeValue::Int(value)) => vec![*value],
        _ => default.to_vec(),
    }
}

fn float_attribute(node: &Node, name: &str, default: f64) -> f64 {
    match node.attributes.get(name) {
        Some(AttributeValue::Float(value)) => *value,
        Some(AttributeValue::Int(value)) => *value as f64,
        _ => default,
    }
}

fn normalize_axis(axis: i64, rank: usize) -> i64 {
    if axis < 0 {
        axis + rank as i64
    } else {
        axis
    }
}

fn normalized_axis(node: &Node, name: &str, rank: usize) -> i64 {
    match node.attributes.get(name) {
        Some(AttributeValue::Int(axis)) => normalize_axis(*axis, rank),
        _ => 0,
    }
}

fn normalized_axes(node: &Node, name: &str, rank: usize) -> Vec<i64> {
    let mut axes = attribute_ints(node, name)
        .iter()
        .map(|axis| normalize_axis(*axis, rank))
        .collect::<Vec<_>>();
    axes.sort_unstable();
    axes
}

/// Per-axis `(start, end, step)` for Core AI's slice, or `None` when an
/// exclusive end before index 0 would be required (negative steps reaching
/// the first element).
fn slice_window(graph: &Graph, node: &Node) -> Option<Vec<(i64, i64, i64)>> {
    let input_shape = &graph.values[node.inputs[0].0].tensor.shape;
    let output_shape = &graph.values[node.outputs[0].0].tensor.shape;
    let rank = input_shape.len();
    let starts = attribute_ints(node, "starts");
    let axes = match node.attributes.get("axes") {
        Some(AttributeValue::Ints(axes)) => axes
            .iter()
            .map(|axis| normalize_axis(*axis, rank) as usize)
            .collect::<Vec<_>>(),
        _ => (0..starts.len()).collect(),
    };
    let steps = match node.attributes.get("steps") {
        Some(AttributeValue::Ints(steps)) => steps.clone(),
        _ => vec![1; starts.len()],
    };
    let plan = kernels::slice_plan(input_shape, &starts, &axes, &steps);
    plan.iter()
        .zip(output_shape)
        .map(|((start, step), length)| {
            let length = *length as i64;
            if length == 0 {
                return None;
            }
            let last = start + (length - 1) * step;
            let end = if *step > 0 { last + 1 } else { last - 1 };
            (end >= 0).then_some((*start, end, *step))
        })
        .collect()
}

/// Writes constant-mode padding as concatenations with constant blocks.
/// Core AI's pad op cannot be persisted in this release, so each padded axis
/// is extended with `np.full` blocks. The result is bound to `target`.
#[allow(clippy::too_many_arguments)]
fn pad_lines(
    code: &mut String,
    target: &str,
    prefix: &str,
    source: &str,
    shape: &[usize],
    before: &[usize],
    after: &[usize],
    value: f64,
    dtype: &DType,
) {
    let mut current = source.to_string();
    let mut current_shape = shape.to_vec();
    let mut step = 0;
    for axis in 0..shape.len() {
        for (amount, is_before) in [(before[axis], true), (after[axis], false)] {
            if amount == 0 {
                continue;
            }
            let mut block_shape = current_shape.clone();
            block_shape[axis] = amount;
            let block = format!("{prefix}_pad{step}");
            let joined = format!("{prefix}_padded{step}");
            step += 1;
            writeln!(
                code,
                "            {block} = coreai.constant(np.full({}, {value:?}, dtype={}))",
                shape_literal(&block_shape),
                numpy_dtype(dtype),
            )
            .expect("write to string");
            let pair = if is_before {
                format!("{block}, {current}")
            } else {
                format!("{current}, {block}")
            };
            writeln!(
                code,
                "            {joined} = coreai.concat(np.array({axis}, dtype=np.int32), [{pair}])",
            )
            .expect("write to string");
            current = joined;
            current_shape[axis] += amount;
        }
    }
    writeln!(code, "            {target} = {current}").expect("write to string");
}

/// Pads the two spatial axes of an NCHW tensor (`pads` = top, left, bottom,
/// right) and returns the name of the padded value.
fn spatial_padding(
    code: &mut String,
    prefix: &str,
    source: String,
    shape: &[usize],
    pads: &[i64],
    value: f64,
    dtype: &DType,
) -> String {
    if pads.iter().all(|pad| *pad == 0) {
        return source;
    }
    let before = [0, 0, pads[0] as usize, pads[1] as usize];
    let after = [0, 0, pads[2] as usize, pads[3] as usize];
    let target = format!("{prefix}_input");
    pad_lines(
        code,
        &target,
        &format!("{prefix}_in"),
        &source,
        shape,
        &before,
        &after,
        value,
        dtype,
    );
    target
}

/// Element counts per output position of an average pool, shared by every
/// batch and channel.
fn average_divisors(
    input_shape: &[usize],
    output_shape: &[usize],
    kernel: &[i64],
    strides: &[i64],
    pads: &[i64],
    include_pad: bool,
) -> Vec<f32> {
    let (height, width) = (input_shape[2] as i64, input_shape[3] as i64);
    let mut divisors = Vec::with_capacity(output_shape[2] * output_shape[3]);
    for out_y in 0..output_shape[2] as i64 {
        for out_x in 0..output_shape[3] as i64 {
            let count = if include_pad {
                kernel[0] * kernel[1]
            } else {
                let rows = (0..kernel[0])
                    .filter(|k| (0..height).contains(&(out_y * strides[0] + k - pads[0])))
                    .count();
                let columns = (0..kernel[1])
                    .filter(|k| (0..width).contains(&(out_x * strides[1] + k - pads[1])))
                    .count();
                (rows * columns) as i64
            };
            divisors.push(count.max(1) as f32);
        }
    }
    divisors
}

fn numpy_dtype(dtype: &DType) -> &'static str {
    match dtype {
        DType::Float16 => "np.float16",
        DType::BFloat16 => "ml_dtypes.bfloat16",
        DType::Float32 => "np.float32",
        DType::Int32 => "np.int32",
        DType::Int64 => "np.int64",
        DType::Bool => "np.bool_",
        _ => unreachable!("validated Core AI dtype"),
    }
}

fn value_variable(value: ValueId) -> String {
    format!("v{}", value.0)
}

fn input_variable(graph: &Graph, value: ValueId) -> String {
    let name = graph.values[value.0].name.as_deref().unwrap_or("");
    let internal_value = name
        .strip_prefix('v')
        .is_some_and(|rest| rest.chars().next().is_some_and(|c| c.is_ascii_digit()));
    if is_python_identifier(name)
        && !matches!(
            name,
            "np" | "coreai" | "ml_dtypes" | "Value" | "TensorSpec" | "Annotated"
        )
        && !name.starts_with("_g0_ir_input_")
        && !internal_value
        && graph
            .inputs
            .iter()
            .filter(|input| graph.values[input.0].name.as_deref() == Some(name))
            .count()
            == 1
    {
        name.to_string()
    } else {
        format!("_g0_ir_input_{}", value.0)
    }
}

fn value_reference(graph: &Graph, value: ValueId) -> String {
    if graph.inputs.contains(&value) {
        input_variable(graph, value)
    } else {
        value_variable(value)
    }
}

fn is_python_identifier(value: &str) -> bool {
    let mut characters = value.chars();
    let Some(first) = characters.next() else {
        return false;
    };
    if !(first == '_' || first.is_ascii_alphabetic())
        || !characters.all(|character| character == '_' || character.is_ascii_alphanumeric())
    {
        return false;
    }
    !matches!(
        value,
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

/// A port shape with each dynamic dimension written as `-1`.
fn port_shape(shape: &[usize], dynamic: Option<&Vec<bool>>) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .enumerate()
            .map(|(axis, d)| {
                if dynamic.is_some_and(|mask| mask[axis]) {
                    "-1".to_string()
                } else {
                    d.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn shape_literal(shape: &[usize]) -> String {
    format!(
        "[{}]",
        shape
            .iter()
            .map(usize::to_string)
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn f32_array_literal(values: &[f32]) -> String {
    format!(
        "[{}]",
        values
            .iter()
            .map(|value| {
                let value = value.to_string();
                if value.contains(['.', 'e', 'E']) {
                    value
                } else {
                    format!("{value}.0")
                }
            })
            .collect::<Vec<_>>()
            .join(", ")
    )
}

fn sanitize_identifier(name: &str) -> String {
    let mut identifier = String::new();
    for character in name.chars() {
        if character.is_ascii_alphanumeric() || character == '_' {
            identifier.push(character);
        } else {
            identifier.push('_');
        }
    }
    if identifier.is_empty() || identifier.chars().next().is_some_and(char::is_numeric) {
        identifier.insert(0, '_');
    }
    identifier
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
