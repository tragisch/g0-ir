//! TensorFlow backend for static float32 graphs with integer indexing. The emitted Python module
//! exposes a callable Model with trainable parameters and SavedModel export.

use std::fmt::Write;
use std::path::Path;

use g0_ir::backends::{inline_external_weights, reject_args, KNOWN_OPSET_VERSIONS};
use g0_ir::{
    AttributeValue, Backend, BackendError, BackendOutput, Capabilities, DType, EmitOptions,
    FileWeightResolver, Graph, Node, Operation, OperationLimits, ProfileRule, TensorData, ValueId,
    WeightStorageDType,
};

const BACKEND: &str = "TensorFlow";

pub fn capabilities() -> Capabilities {
    use Operation::*;
    let mut profile = Capabilities::new(BACKEND)
        .with_opset_versions(KNOWN_OPSET_VERSIONS)
        .with_operations([
            Input,
            Constant,
            MatMul,
            Add,
            Sub,
            Mul,
            Div,
            Neg,
            Exp,
            Sqrt,
            Log,
            Erf,
            Abs,
            Sin,
            Cos,
            Pow,
            Min,
            Max,
            Clip,
            ReLU,
            Sigmoid,
            Tanh,
            SiLU,
            GELU,
            Softmax,
            Reshape,
            Transpose,
            Expand,
            Conv2D,
            MaxPool2D,
            AveragePool2D,
            BatchNorm2D,
            LayerNorm,
            RMSNorm,
            MaskedSoftmax,
            ReduceMean,
            ReduceSum,
            Gather,
        ])
        .with_dtypes([DType::Float32, DType::Int32, DType::Int64])
        .with_external_weights([WeightStorageDType::Float32])
        .with_multiple_outputs(true);
    for op in &profile.operations {
        if !matches!(
            op,
            Input | Constant | Add | Sub | Mul | Reshape | Transpose | Expand | Gather
        ) {
            profile.limits.insert(
                op.as_str().into(),
                OperationLimits::new().with_rule(ProfileRule::FloatInputs),
            );
        }
    }
    profile
}

#[derive(Clone, Copy, Debug, Default)]
pub struct TensorFlowBackend;

impl Backend for TensorFlowBackend {
    fn name(&self) -> &str {
        "tensorflow"
    }

    fn description(&self) -> &str {
        "validate and emit a TensorFlow module (tf.Module)"
    }

    fn capabilities(&self) -> Capabilities {
        capabilities()
    }

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        reject_args(BACKEND, options)?;
        emit_module(graph, options.weights_dir.as_deref()).map(BackendOutput::Text)
    }
}

/// Emit the supplied graph without folding trainable weights.
pub fn emit(graph: &Graph) -> Result<String, BackendError> {
    emit_module(graph, None)
}

// Follow layout operations back to the original weight or linear transformation.
fn source(graph: &Graph, mut id: ValueId) -> ValueId {
    while let Some(producer) = graph.values[id.0].producer {
        let node = &graph.nodes[producer.0];
        match node.operation {
            Operation::Reshape | Operation::Transpose | Operation::Expand => id = node.inputs[0],
            _ => break,
        }
    }
    id
}

fn trainable_parameters(graph: &Graph) -> Vec<bool> {
    let mut parameters = vec![false; graph.values.len()];
    for node in &graph.nodes {
        let trainable = match node.operation {
            Operation::MatMul => &node.inputs[..],
            Operation::Gather => &node.inputs[..1],
            Operation::Conv2D | Operation::LayerNorm | Operation::RMSNorm => &node.inputs[1..],
            Operation::BatchNorm2D => &node.inputs[1..3],
            Operation::Add | Operation::Sub => {
                for i in 0..2 {
                    let other = source(graph, node.inputs[1 - i]);
                    if graph.values[other.0].producer.is_some_and(|p| {
                        matches!(
                            graph.nodes[p.0].operation,
                            Operation::MatMul | Operation::Conv2D
                        )
                    }) {
                        parameters[source(graph, node.inputs[i]).0] = true;
                    }
                }
                continue;
            }
            _ => continue,
        };
        for &id in trainable {
            parameters[source(graph, id).0] = true;
        }
    }
    parameters
}

fn python_string(text: &str) -> String {
    // Python and Rust spell Unicode escapes differently. Escape only the
    // characters that can break a quoted Python literal.
    format!(
        "'{}'",
        text.replace('\\', "\\\\")
            .replace('\'', "\\'")
            .replace('\n', "\\n")
            .replace('\r', "\\r")
            .replace('\0', "\\x00")
    )
}

fn number(x: f32) -> String {
    if x.is_finite() {
        format!("{x:?}")
    } else {
        format!("float('{x}')")
    }
}

fn emit_module(graph: &Graph, weights_dir: Option<&Path>) -> Result<String, BackendError> {
    capabilities().check(graph)?;
    if !graph.state.is_empty() {
        return Err(BackendError::Other {
            backend: BACKEND.into(),
            message: "stateful graphs are not supported".into(),
        });
    }
    let graph = inline_external_weights(
        graph,
        &FileWeightResolver::new(weights_dir.unwrap_or_else(|| Path::new("."))),
        BACKEND,
    )?;
    let graph = &graph;
    let mut inputs = graph.inputs.clone();
    inputs.sort_unstable();
    let mut declared: Vec<_> = graph
        .nodes
        .iter()
        .filter(|node| node.operation == Operation::Input)
        .map(|node| node.outputs[0])
        .collect();
    declared.sort_unstable();
    if inputs != declared || graph.outputs.is_empty() {
        return Err(BackendError::Other {
            backend: BACKEND.into(),
            message: "expected each Input once in graph.inputs and at least one output".into(),
        });
    }
    let order = g0_ir::validation::topological_order(graph)?;
    let parameters = trainable_parameters(graph);
    let mut code =
        String::from("# Generated by the G0-IR TensorFlow backend.\nimport tensorflow as tf\n");
    let uses = |op| graph.nodes.iter().any(|node| node.operation == op);
    if uses(Operation::Gather) {
        code.push_str(
            r#"

def _gather(table, indices, axis):
    # G0-IR wraps negative indices once. Out-of-range indices must still fail.
    indices = tf.where(indices < 0, indices + table.shape[axis], indices)
    return tf.gather(table, indices, axis=axis)
"#,
        );
    }
    if uses(Operation::Conv2D) {
        code.push_str(
            r#"

def _conv2d(x, weight, bias, strides, pads, dilations, groups):
    x = tf.pad(tf.transpose(x, [0, 2, 3, 1]), pads)
    weight = tf.transpose(weight, [2, 3, 1, 0])
    if dilations != [1, 1]:
        # CPU filter gradients require unit dilation. Insert zeros between
        # kernel samples while keeping the original trainable parameter.
        h, w, channels, filters = weight.shape
        dh, dw = dilations
        grid = tf.meshgrid(tf.range(h) * dh, tf.range(w) * dw, indexing='ij')
        size = [(h - 1) * dh + 1, (w - 1) * dw + 1, channels, filters]
        weight = tf.scatter_nd(tf.stack(grid, axis=-1), weight, size)
    if groups == 1:
        y = tf.nn.conv2d(x, weight, strides, 'VALID')
    else:
        # The fused CPU Conv2D + BiasAdd kernel cannot process groups.
        parts = zip(tf.split(x, groups, axis=3), tf.split(weight, groups, axis=3))
        y = tf.concat([tf.nn.conv2d(a, w, strides, 'VALID')
                       for a, w in parts], axis=3)
    if bias is not None:
        y = tf.nn.bias_add(y, bias)
    return tf.transpose(y, [0, 3, 1, 2])
"#,
        );
    }
    if uses(Operation::MaxPool2D) || uses(Operation::AveragePool2D) {
        code.push_str(
            r#"

def _pool2d(x, kernel, strides, pads, average, include_pad):
    x = tf.transpose(x, [0, 2, 3, 1])
    padded = tf.pad(x, pads, constant_values=0.0 if average else float('-inf'))
    if average:
        y = tf.nn.avg_pool2d(padded, kernel, strides, 'VALID')
    else:
        y = tf.nn.max_pool2d(padded, kernel, strides, 'VALID')
    # Explicit padding counts as real input to TensorFlow. Recover the
    # fraction of valid cells for averages and detect empty max windows.
    empty_possible = max(pads[1]) >= kernel[0] or max(pads[2]) >= kernel[1]
    if (average and not include_pad and any(map(any, pads))) or (not average and empty_possible):
        valid = tf.pad(tf.ones_like(x[:1, :, :, :1]), pads)
        fraction = tf.nn.avg_pool2d(valid, kernel, strides, 'VALID')
        if average:
            y = tf.math.divide_no_nan(y, fraction)
        else:
            y = tf.where(fraction > 0, y, float('-inf'))
    return tf.transpose(y, [0, 3, 1, 2])
"#,
        );
    }
    if uses(Operation::LayerNorm) || uses(Operation::RMSNorm) {
        code.push_str(
            r#"

def _norm(x, axes, epsilon, center, scale, bias):
    if center:
        x = x - tf.reduce_mean(x, axis=axes, keepdims=True)
    variance = tf.reduce_mean(tf.square(x), axis=axes, keepdims=True)
    y = x * tf.math.rsqrt(variance + epsilon)
    if scale is not None:
        y = y * scale
    if bias is not None:
        y = y + bias
    return y
"#,
        );
    }
    code.push_str("\n\nclass Model(tf.Module):\n");
    let names = graph
        .inputs
        .iter()
        .map(|id| python_string(graph.values[id.0].name.as_deref().unwrap_or("")))
        .collect::<Vec<_>>();
    writeln!(code, "    INPUTS = [{}]\n", names.join(", ")).unwrap();
    code.push_str("    def __init__(self):\n        super().__init__()\n");
    for value in &graph.values {
        let id = value.id.0;
        let shape = &value.tensor.shape;
        let tensor = match &value.data {
            None => continue,
            Some(TensorData::Float32(data)) => {
                format!("tf.constant({data:?}, dtype=tf.float32, shape={shape:?})")
            }
            Some(TensorData::Int64(data)) => format!(
                "tf.constant({data:?}, dtype=tf.{}, shape={shape:?})",
                value.tensor.dtype.as_str()
            ),
            Some(TensorData::External(_)) => {
                unreachable!("external weights resolved before emission")
            }
            _ => unreachable!("checked TensorFlow constants"),
        };
        if parameters[id] && value.tensor.dtype == DType::Float32 {
            writeln!(
                code,
                "        self.v{id} = tf.Variable({tensor}, name='v{id}')"
            )
            .unwrap();
        } else {
            writeln!(code, "        self.v{id} = {tensor}").unwrap();
        }
    }
    code.push_str("\n    @tf.function(input_signature=[\n");
    for (i, id) in graph.inputs.iter().enumerate() {
        let tensor = &graph.values[id.0].tensor;
        writeln!(
            code,
            "        tf.TensorSpec({:?}, tf.{}, name='input_{i}'),",
            tensor.shape,
            tensor.dtype.as_str()
        )
        .unwrap();
    }
    code.push_str("    ])\n    def __call__(self");
    for id in &graph.inputs {
        write!(code, ", v{}", id.0).unwrap();
    }
    code.push_str("):\n");
    for id in order {
        let node = &graph.nodes[id.0];
        if node.operation == Operation::Input {
            continue;
        }
        let out = node.outputs[0].0;
        let expr = expression(graph, node)?;
        writeln!(code, "        v{out} = {expr}").unwrap();
    }
    let outputs = graph
        .outputs
        .iter()
        .map(|id| format!("v{}", id.0))
        .collect::<Vec<_>>();
    writeln!(code, "        return {}", outputs.join(", ")).unwrap();
    code.push_str(
        r#"
    def export(self, path):
        tf.saved_model.save(self, path, signatures=self.__call__.get_concrete_function())
"#,
    );
    Ok(code)
}

fn expression(graph: &Graph, node: &Node) -> Result<String, BackendError> {
    use Operation::*;
    let out = node.outputs[0].0;
    let shape = &graph.values[out].tensor.shape;
    let x = || format!("v{}", node.inputs[0].0);
    let unary = |f: &str| format!("tf.{f}({})", x());
    let binary = |f: &str| format!("tf.{f}({}, v{})", x(), node.inputs[1].0);
    let arg = |i: usize| {
        node.inputs
            .get(i)
            .map_or_else(|| "None".to_owned(), |id| format!("v{}", id.0))
    };
    let ints = |name: &str| match node.attributes.get(name) {
        Some(AttributeValue::Ints(values)) => Some(values.as_slice()),
        _ => None,
    };
    let float = |name: &str, default| {
        number(match node.attributes.get(name) {
            Some(AttributeValue::Float(v)) => *v as f32,
            Some(AttributeValue::Int(v)) => *v as f32,
            _ => default,
        })
    };
    Ok(match node.operation {
        Constant => format!("self.v{out}"),
        MatMul => binary("matmul"),
        ReduceMean | ReduceSum => {
            let function = if node.operation == ReduceMean {
                "reduce_mean"
            } else {
                "reduce_sum"
            };
            let axes = ints("axes").expect("validated reduction axes");
            let keep = if matches!(
                node.attributes.get("keepdims"),
                Some(AttributeValue::Bool(false))
            ) {
                "False"
            } else {
                "True"
            };
            format!("tf.{function}({}, axis={axes:?}, keepdims={keep})", x())
        }
        Gather => {
            let AttributeValue::Int(axis) = &node.attributes["axis"] else {
                unreachable!("validated gather axis")
            };
            format!("_gather({}, {}, {axis})", x(), arg(1))
        }
        Conv2D | MaxPool2D | AveragePool2D => {
            let p = ints("pads").unwrap_or(&[0; 4]);
            let pads = [[0, 0], [p[0], p[2]], [p[1], p[3]], [0, 0]];
            if node.operation == Conv2D {
                let groups = match node.attributes.get("groups") {
                    Some(AttributeValue::Int(n)) => *n as usize,
                    _ => 1,
                };
                if groups == 0 {
                    return Err(BackendError::ProfileViolation {
                        backend: BACKEND.into(),
                        node: node.id,
                        reason: "groups must be positive".into(),
                    });
                }
                if shape[1].checked_rem(groups) != Some(0) {
                    return Err(BackendError::ProfileViolation {
                        backend: BACKEND.into(),
                        node: node.id,
                        reason: "output channels must be divisible by groups".into(),
                    });
                }
                let strides = ints("strides").unwrap_or(&[1, 1]);
                let dilations = ints("dilations").unwrap_or(&[1, 1]);
                format!(
                    "_conv2d({}, {}, {}, {strides:?}, {pads:?}, {dilations:?}, {groups})",
                    x(),
                    arg(1),
                    arg(2)
                )
            } else {
                let kernel = ints("kernel").expect("validated pool kernel");
                let strides = ints("strides").unwrap_or(kernel);
                let average = if node.operation == AveragePool2D {
                    "True"
                } else {
                    "False"
                };
                let include_pad = match (&node.operation, node.attributes.get("count_include_pad"))
                {
                    (AveragePool2D, Some(AttributeValue::Bool(true))) => "True",
                    (MaxPool2D, _) | (_, None | Some(AttributeValue::Bool(false))) => "False",
                    _ => {
                        return Err(BackendError::ProfileViolation {
                            backend: BACKEND.into(),
                            node: node.id,
                            reason: "count_include_pad must be boolean".into(),
                        })
                    }
                };
                format!(
                    "_pool2d({}, {kernel:?}, {strides:?}, {pads:?}, {average}, {include_pad})",
                    x()
                )
            }
        }
        BatchNorm2D => {
            let channel = |i| format!("tf.reshape({}, [1, -1, 1, 1])", arg(i));
            format!(
                "tf.nn.batch_normalization({}, {}, {}, {}, {}, {})",
                x(),
                channel(3),
                channel(4),
                channel(2),
                channel(1),
                float("epsilon", 1e-5)
            )
        }
        LayerNorm | RMSNorm => {
            let rank = ints("normalized_shape")
                .expect("validated normalization shape")
                .len();
            let axes: Vec<_> = (shape.len() - rank..shape.len()).collect();
            let center = if node.operation == LayerNorm {
                "True"
            } else {
                "False"
            };
            format!(
                "_norm({}, {axes:?}, {}, {center}, {}, {})",
                x(),
                float("epsilon", 1e-5),
                arg(1),
                arg(2)
            )
        }
        Add => binary("add"),
        Sub => binary("subtract"),
        Mul => binary("multiply"),
        Div => binary("divide"),
        Min => binary("minimum"),
        Max => binary("maximum"),
        Pow => binary("pow"),
        Neg => unary("negative"),
        Exp => unary("exp"),
        Sqrt => unary("sqrt"),
        Log => unary("math.log"),
        Erf => unary("math.erf"),
        Abs => unary("abs"),
        Sin => unary("sin"),
        Cos => unary("cos"),
        ReLU => unary("nn.relu"),
        Sigmoid => unary("math.sigmoid"),
        Tanh => unary("math.tanh"),
        SiLU => unary("nn.silu"),
        GELU => {
            let exact = matches!(node.attributes.get("approximate"), Some(AttributeValue::String(mode)) if mode == "none");
            let approximate = if exact { "False" } else { "True" };
            format!("tf.nn.gelu({}, approximate={approximate})", x())
        }
        Clip => {
            format!(
                "tf.clip_by_value({}, {}, {})",
                x(),
                float("min", f32::NEG_INFINITY),
                float("max", f32::INFINITY)
            )
        }
        Softmax | MaskedSoftmax => {
            let axis = match node.attributes.get("axis") {
                Some(AttributeValue::Int(axis)) => *axis,
                None if !shape.is_empty() => -1,
                _ => {
                    return Err(BackendError::UnsupportedSoftmaxAxis {
                        backend: BACKEND.into(),
                        node: node.id,
                    })
                }
            };
            let probabilities = format!("tf.nn.softmax({}, axis={axis})", x());
            if node.operation == MaskedSoftmax {
                let mask = float("mask_value", f32::NAN);
                format!("tf.where(tf.reduce_all(tf.equal({}, {mask}), axis={axis}, keepdims=True), 0.0, {probabilities})", x())
            } else {
                probabilities
            }
        }
        Reshape => format!("tf.reshape({}, {shape:?})", x()),
        Expand => format!("tf.broadcast_to({}, {shape:?})", x()),
        Transpose => {
            let AttributeValue::Ints(perm) = &node.attributes["perm"] else {
                unreachable!("validated permutation")
            };
            format!("tf.transpose({}, perm={perm:?})", x())
        }
        _ => unreachable!("checked TensorFlow capabilities"),
    })
}
