use super::*;

// links: DES-NUM-004
// satisfies: REQ-NUM-006
// links: DES-RUST-003
// satisfies: REQ-RUST-004
// satisfies: REQ-RUST-005
// satisfies: REQ-RUST-006
// satisfies: REQ-RUST-007
pub(super) fn emit_operation(
    graph: &Graph,
    node: &Node,
    names: &[String],
    reuse_first: bool,
    broadcast_operands: &[Option<ValueId>],
    packed_matrices: &[bool],
    code: &mut String,
) {
    let output = node.outputs[0];
    let name = |id: ValueId| names[id.0].as_str();
    let output_name = name(output);
    match node.operation {
        Operation::Input | Operation::Constant => unreachable!("handled before arithmetic"),
        Operation::Add if is_f64(graph, output) => {
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::broadcast_binary(&{}, &{}, &{}, &{}, &{}, g0_ir_kernels::add);",
                    name(node.inputs[0]),
                    shape_literal(&graph.values[node.inputs[0].0].tensor.shape),
                    name(node.inputs[1]),
                    shape_literal(&graph.values[node.inputs[1].0].tensor.shape),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
        }
        Operation::Add | Operation::Sub | Operation::Mul if is_integer(graph, output) => {
            let narrow = graph.values[output.0].tensor.dtype == DType::Int32;
            let function = match node.operation {
                Operation::Add if narrow => "add_i32",
                Operation::Sub if narrow => "sub_i32",
                Operation::Mul if narrow => "mul_i32",
                Operation::Add => "add_i64",
                Operation::Sub => "sub_i64",
                _ => "mul_i64",
            };
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::broadcast_binary(&{}, &{}, &{}, &{}, &{}, g0_ir_kernels::{function});",
                    name(node.inputs[0]),
                    shape_literal(&graph.values[node.inputs[0].0].tensor.shape),
                    name(node.inputs[1]),
                    shape_literal(&graph.values[node.inputs[1].0].tensor.shape),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
        }
        Operation::Add => {
            let left = node.inputs[0];
            let right = node.inputs[1];
            if reuse_first
                && graph.values[left.0].tensor.shape == graph.values[output.0].tensor.shape
            {
                writeln!(
                    code,
                    "    let {output_name} = g0_ir_add_in_place({}, &{}, &{}, &{});",
                    name(left),
                    name(right),
                    shape_literal(&graph.values[right.0].tensor.shape),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
            } else {
                writeln!(
                    code,
                    "    let {output_name} = g0_ir_add(&{}, &{}, &{}, &{}, &{});",
                    name(left),
                    shape_literal(&graph.values[left.0].tensor.shape),
                    name(right),
                    shape_literal(&graph.values[right.0].tensor.shape),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
            }
        }
        Operation::MatMul => {
            let call = match matmul_plan(graph, node, broadcast_operands) {
                    MatMulPlan::Tall {left,right,m:1,k,n} if packed_matrices[right.0] => format!(
                        "g0_ir_matrix_vector(&{}, &{}, {k}, {n})",
                        name(left),name(right)
                    ),
                    MatMulPlan::Tall { left, right, m, k, n } => format!(
                        "g0_ir_matmul(&{}, &{}, {m}, {k}, {n})",
                        name(left),
                        name(right),
                    ),
                    MatMulPlan::Batched {
                        left,
                        right,
                        batches,
                        left_stride,
                        right_stride,
                        m,
                        k,
                        n,
                    } => format!(
                        "g0_ir_batched_matmul(&{}, &{}, {batches}, {left_stride}, {right_stride}, {m}, {k}, {n})",
                        name(left),
                        name(right),
                    ),
                    MatMulPlan::General { left, right } => format!(
                        "g0_ir_kernels::matmul(&{}, &{}, &{}, &{}, &{})",
                        name(left),
                        shape_literal(&graph.values[left.0].tensor.shape),
                        name(right),
                        shape_literal(&graph.values[right.0].tensor.shape),
                        shape_literal(&graph.values[output.0].tensor.shape),
                    ),
                };
            writeln!(code, "    let {output_name} = {call};").expect("write to string");
        }
        Operation::ReLU => {
            let input = node.inputs[0];
            if reuse_first {
                writeln!(code, "    let mut {output_name} = {};", name(input))
                    .expect("write to string");
                writeln!(
                    code,
                    "    for value in &mut {output_name} {{ *value = (*value).max(0.0); }}"
                )
                .expect("write to string");
            } else {
                writeln!(
                        code,
                        "    let {output_name} = {}.iter().map(|&value| value.max(0.0)).collect::<Vec<_>>();",
                        name(input)
                    )
                    .expect("write to string");
            }
        }
        // The inline form below differs from the kernel by an ulp for
        // negative inputs; float64 code uses the kernel, so it matches the
        // reference executor exactly.
        Operation::Sigmoid if is_f64(graph, output) => {
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::unary(&{}, g0_ir_kernels::sigmoid);",
                name(node.inputs[0]),
            )
            .expect("write to string");
        }
        Operation::Sigmoid => {
            let input = node.inputs[0];
            if reuse_first {
                writeln!(code, "    let mut {output_name} = {};", name(input))
                    .expect("write to string");
                writeln!(
                        code,
                        "    for value in &mut {output_name} {{ *value = 1.0 / (1.0 + (-*value).exp()); }}"
                    )
                    .expect("write to string");
            } else {
                writeln!(
                        code,
                        "    let {output_name} = {}.iter().map(|&value| 1.0 / (1.0 + (-value).exp())).collect::<Vec<_>>();",
                        name(input)
                    )
                    .expect("write to string");
            }
        }
        Operation::Tanh => {
            let input = node.inputs[0];
            if reuse_first {
                writeln!(code, "    let mut {output_name} = {};", name(input))
                    .expect("write to string");
                writeln!(
                    code,
                    "    for value in &mut {output_name} {{ *value = (*value).tanh(); }}"
                )
                .expect("write to string");
            } else {
                writeln!(
                        code,
                        "    let {output_name} = {}.iter().map(|&value| value.tanh()).collect::<Vec<_>>();",
                        name(input)
                    )
                    .expect("write to string");
            }
        }
        Operation::Softmax
            if is_f64(graph, output)
                || softmax_axis(graph, node) + 1
                    != graph.values[node.inputs[0].0].tensor.shape.len() =>
        {
            let input = node.inputs[0];
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::softmax(&{}, &{}, {});",
                name(input),
                shape_literal(&graph.values[input.0].tensor.shape),
                softmax_axis(graph, node),
            )
            .expect("write to string");
        }
        Operation::Softmax => {
            let input = node.inputs[0];
            let last_dimension = graph.values[input.0]
                .tensor
                .shape
                .last()
                .expect("validated executable softmax shape");
            if reuse_first {
                writeln!(code, "    let mut {output_name} = {};", name(input))
                    .expect("write to string");
                writeln!(
                    code,
                    "    g0_ir_softmax_last_axis_in_place(&mut {output_name}, {});",
                    last_dimension
                )
                .expect("write to string");
            } else {
                writeln!(
                    code,
                    "    let {output_name} = g0_ir_softmax_last_axis(&{}, {});",
                    name(input),
                    last_dimension
                )
                .expect("write to string");
            }
        }
        Operation::MaskedSoftmax => {
            let input = node.inputs[0];
            let mask_value = if is_f64(graph, output) {
                format_f64(attribute_f64(node, "mask_value", f64::NAN))
            } else {
                format_f32(masked_softmax_value(node))
            };
            if is_f64(graph, output)
                || softmax_axis(graph, node) + 1 != graph.values[input.0].tensor.shape.len()
            {
                writeln!(
                        code,
                        "    let {output_name} = g0_ir_kernels::masked_softmax(&{}, &{}, {}, {mask_value});",
                        name(input),
                        shape_literal(&graph.values[input.0].tensor.shape),
                        softmax_axis(graph, node),
                    )
                    .expect("write to string");
            } else {
                let last_dimension = graph.values[input.0]
                    .tensor
                    .shape
                    .last()
                    .expect("validated executable softmax shape");
                if reuse_first {
                    writeln!(code, "    let mut {output_name} = {};", name(input))
                        .expect("write to string");
                } else {
                    writeln!(
                        code,
                        "    let mut {output_name} = {}.to_vec();",
                        name(input)
                    )
                    .expect("write to string");
                }
                writeln!(
                        code,
                        "    g0_ir_masked_softmax_last_axis_in_place(&mut {output_name}, {last_dimension}, {mask_value});",
                    )
                    .expect("write to string");
            }
        }
        Operation::Reshape => {
            let input = node.inputs[0];
            if reuse_first {
                writeln!(code, "    let {output_name} = {};", name(input))
                    .expect("write to string");
            } else {
                writeln!(code, "    let {output_name} = {}.to_vec();", name(input))
                    .expect("write to string");
            }
        }
        Operation::Transpose if !is_float(graph, output) => {
            let input = node.inputs[0];
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::transpose(&{}, &{}, &{}, &{});",
                name(input),
                shape_literal(&graph.values[input.0].tensor.shape),
                shape_literal(&attribute_usizes(node, "perm", &[])),
                shape_literal(&graph.values[output.0].tensor.shape),
            )
            .expect("write to string");
        }
        Operation::Transpose => {
            let input = node.inputs[0];
            let input_shape = &graph.values[input.0].tensor.shape;
            let perm = match node.attributes.get("perm") {
                Some(AttributeValue::Ints(p)) => p.iter().map(|&x| x as usize).collect::<Vec<_>>(),
                _ => unreachable!("validated transpose perm"),
            };
            writeln!(
                code,
                "    let {output_name} = g0_ir_transpose(&{}, &{}, &{});",
                name(input),
                shape_literal(input_shape),
                shape_literal(&perm),
            )
            .expect("write to string");
        }
        Operation::Sub
        | Operation::Mul
        | Operation::Div
        | Operation::Pow
        | Operation::Min
        | Operation::Max => {
            let function = match node.operation {
                Operation::Sub => "sub",
                Operation::Mul => "mul",
                Operation::Pow => "pow",
                Operation::Min => "minimum",
                Operation::Max => "maximum",
                _ => "div",
            };
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::broadcast_binary(&{}, &{}, &{}, &{}, &{}, g0_ir_kernels::{function});",
                    name(node.inputs[0]),
                    shape_literal(&graph.values[node.inputs[0].0].tensor.shape),
                    name(node.inputs[1]),
                    shape_literal(&graph.values[node.inputs[1].0].tensor.shape),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
        }
        Operation::Neg
        | Operation::Exp
        | Operation::Sqrt
        | Operation::GELU
        | Operation::SiLU
        | Operation::Erf
        | Operation::Log
        | Operation::Abs
        | Operation::Sin
        | Operation::Cos => {
            let function = match node.operation {
                Operation::Neg => "neg",
                Operation::Abs => "abs",
                Operation::Sin => "sin",
                Operation::Cos => "cos",
                Operation::Exp => "exp",
                Operation::Sqrt => "sqrt",
                Operation::GELU
                    if matches!(
                        node.attributes.get("approximate"),
                        Some(AttributeValue::String(mode)) if mode == "none"
                    ) =>
                {
                    "gelu_exact"
                }
                Operation::GELU => "gelu",
                Operation::Erf => "erf",
                Operation::Log => "log",
                _ => "silu",
            };
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::unary(&{}, g0_ir_kernels::{function});",
                name(node.inputs[0]),
            )
            .expect("write to string");
        }
        Operation::Clip => {
            let bound = |name: &str, default: f64| {
                let scalar = match node.attributes.get(name) {
                    Some(AttributeValue::Float(value)) => *value,
                    Some(AttributeValue::Int(value)) => *value as f64,
                    _ => default,
                };
                float_literal(graph, output, scalar)
            };
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::unary(&{}, |value| g0_ir_kernels::clip(value, {}, {}));",
                    name(node.inputs[0]),
                    bound("min", f64::NEG_INFINITY),
                    bound("max", f64::INFINITY),
                )
                .expect("write to string");
        }
        Operation::ArgMax => {
            let input = node.inputs[0];
            let input_shape = &graph.values[input.0].tensor.shape;
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::argmax(&{}, &{}, {});",
                name(input),
                shape_literal(input_shape),
                normalized_axis(node, "axis", input_shape.len()),
            )
            .expect("write to string");
        }
        Operation::ReduceMean
        | Operation::ReduceSum
        | Operation::ReduceMax
        | Operation::ReduceMin => {
            let input = node.inputs[0];
            let input_shape = &graph.values[input.0].tensor.shape;
            let axes = normalized_axes(node, "axes", input_shape.len());
            let keepdims = !matches!(
                node.attributes.get("keepdims"),
                Some(AttributeValue::Bool(false))
            );
            let reduction = match node.operation {
                Operation::ReduceMean => "Mean",
                Operation::ReduceSum => "Sum",
                Operation::ReduceMin => "Min",
                _ => "Max",
            };
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::reduce(&{}, &{}, &{}, {keepdims}, g0_ir_kernels::Reduction::{reduction}).expect(\"cannot reduce over an empty dimension\");",
                    name(input),
                    shape_literal(input_shape),
                    shape_literal(&axes),
                )
                .expect("write to string");
        }
        Operation::Concat => {
            let output_shape = &graph.values[output.0].tensor.shape;
            let axis = normalized_axis(node, "axis", output_shape.len());
            let parts = node
                .inputs
                .iter()
                .map(|input| {
                    format!(
                        "(&{}[..], &{}[..])",
                        name(*input),
                        shape_literal(&graph.values[input.0].tensor.shape)
                    )
                })
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::concat(&[{parts}], {axis}, &{});",
                shape_literal(output_shape),
            )
            .expect("write to string");
        }
        Operation::Slice => {
            let input = node.inputs[0];
            let input_shape = &graph.values[input.0].tensor.shape;
            let starts = attribute_ints(node, "starts").unwrap_or_default();
            let axes = match node.attributes.get("axes") {
                Some(AttributeValue::Ints(axes)) => axes
                    .iter()
                    .map(|axis| normalize_axis(*axis, input_shape.len()))
                    .collect::<Vec<_>>(),
                _ => (0..starts.len()).collect(),
            };
            let steps = match node.attributes.get("steps") {
                Some(AttributeValue::Ints(steps)) => steps.clone(),
                _ => vec![1; starts.len()],
            };
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::slice(&{value}, &{shape}, &g0_ir_kernels::slice_plan(&{shape}, &{starts}, &{axes}, &{steps}), &{});",
                    shape_literal(&graph.values[output.0].tensor.shape),
                    value = name(input),
                    shape = shape_literal(input_shape),
                    starts = int_literal(&starts),
                    axes = shape_literal(&axes),
                    steps = int_literal(&steps),
                )
                .expect("write to string");
        }
        Operation::Expand if broadcast_operands[output.0].is_some() => {}
        Operation::Expand
            if graph.values[node.inputs[0].0].tensor.shape
                == graph.values[output.0].tensor.shape =>
        {
            let input = node.inputs[0];
            let source = name(input);
            if reuse_first {
                writeln!(code, "    let {output_name} = {source};")
            } else {
                writeln!(code, "    let {output_name} = {source}.to_vec();")
            }
            .expect("write to string");
        }
        Operation::Expand => {
            let input = node.inputs[0];
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::expand(&{}, &{}, &{});",
                name(input),
                shape_literal(&graph.values[input.0].tensor.shape),
                shape_literal(&graph.values[output.0].tensor.shape),
            )
            .expect("write to string");
        }
        Operation::Squeeze | Operation::Unsqueeze => {
            let input = node.inputs[0];
            let source = name(input);
            if reuse_first {
                writeln!(code, "    let {output_name} = {source};")
            } else {
                writeln!(code, "    let {output_name} = {source}.to_vec();")
            }
            .expect("write to string");
        }
        Operation::Equal
        | Operation::Less
        | Operation::LessOrEqual
        | Operation::Greater
        | Operation::GreaterOrEqual
        | Operation::And
        | Operation::Or => {
            let function = match node.operation {
                Operation::Equal => "equal",
                Operation::Less => "less",
                Operation::LessOrEqual => "less_or_equal",
                Operation::Greater => "greater",
                Operation::GreaterOrEqual => "greater_or_equal",
                Operation::And => "and",
                _ => "or",
            };
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::broadcast_map(&{}, &{}, &{}, &{}, &{}, g0_ir_kernels::{function});",
                    name(node.inputs[0]),
                    shape_literal(&graph.values[node.inputs[0].0].tensor.shape),
                    name(node.inputs[1]),
                    shape_literal(&graph.values[node.inputs[1].0].tensor.shape),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
        }
        Operation::Not => {
            writeln!(
                code,
                "    let {output_name} = {}.iter().map(|value| !value).collect::<Vec<bool>>();",
                name(node.inputs[0]),
            )
            .expect("write to string");
        }
        Operation::Cast => {
            let input = node.inputs[0];
            let target = &graph.values[output.0].tensor.dtype;
            let conversion = match (rust_type(graph, input), rust_type(graph, output)) {
                ("f32", "f32") | ("f64", "f64") | ("i64", "i64") | ("bool", "bool") => "value",
                ("f32", "f64") => "f64::from(value)",
                ("f64", "f32") | ("i64", "f32") => "value as f32",
                ("i64", "f64") => "value as f64",
                ("bool", "f32") => "f32::from(u8::from(value))",
                ("bool", "f64") => "f64::from(u8::from(value))",
                ("f32" | "f64", "bool") => "value != 0.0",
                ("i64", "bool") => "value != 0",
                ("f32" | "f64", _) => "value as i64",
                _ => "i64::from(value)",
            };
            let wrap = if *target == DType::Int32 {
                " as i32 as i64"
            } else {
                ""
            };
            writeln!(
                    code,
                    "    let {output_name} = {}.iter().map(|&value| ({conversion}){wrap}).collect::<Vec<{}>>();",
                    name(input),
                    rust_type(graph, output),
                )
                .expect("write to string");
        }
        Operation::Range => {
            let number = |name: &str| match node.attributes.get(name) {
                Some(AttributeValue::Int(value)) => *value as f64,
                Some(AttributeValue::Float(value)) => *value,
                _ => unreachable!("validated range attribute"),
            };
            let length = graph.values[output.0].tensor.shape[0];
            let literals = if is_float(graph, output) {
                crate::kernels::range_float::<f32>(number("start"), number("delta"), length)
                    .into_iter()
                    .map(format_f32)
                    .collect::<Vec<_>>()
            } else if is_f64(graph, output) {
                crate::kernels::range_float::<f64>(number("start"), number("delta"), length)
                    .into_iter()
                    .map(format_f64)
                    .collect::<Vec<_>>()
            } else {
                crate::kernels::range_i64(
                    crate::graph::range_integer(&node.attributes["start"])
                        .expect("validated integer start"),
                    crate::graph::range_integer(&node.attributes["delta"])
                        .expect("validated integer delta"),
                    length,
                )
                .into_iter()
                .map(|value| format!("{value}i64"))
                .collect::<Vec<_>>()
            };
            writeln!(
                code,
                "    let {output_name}: Vec<{}> = vec![{}];",
                rust_type(graph, output),
                literals.join(", ")
            )
            .expect("write to string");
        }
        Operation::Gather => {
            let data = node.inputs[0];
            let data_shape = &graph.values[data.0].tensor.shape;
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::gather(&{}, &{}, &{}, {}).expect(\"gather index out of range\");",
                    name(data),
                    shape_literal(data_shape),
                    name(node.inputs[1]),
                    normalized_axis(node, "axis", data_shape.len()),
                )
                .expect("write to string");
        }
        Operation::Where => {
            let shape =
                |index: usize| shape_literal(&graph.values[node.inputs[index].0].tensor.shape);
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::where_select(&{}, &{}, &{}, &{}, &{}, &{}, &{});",
                    name(node.inputs[0]),
                    shape(0),
                    name(node.inputs[1]),
                    shape(1),
                    name(node.inputs[2]),
                    shape(2),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
        }
        Operation::Pad => {
            let input = node.inputs[0];
            let pads = attribute_ints(node, "pads")
                .unwrap_or_default()
                .iter()
                .map(|pad| *pad as usize)
                .collect::<Vec<_>>();
            writeln!(
                code,
                "    let {output_name} = g0_ir_kernels::pad(&{}, &{}, &{}, {}, &{});",
                name(input),
                shape_literal(&graph.values[input.0].tensor.shape),
                shape_literal(&pads),
                element_literal(graph, output, attribute_f64(node, "value", 0.0)),
                shape_literal(&graph.values[output.0].tensor.shape),
            )
            .expect("write to string");
        }
        Operation::Conv2D => {
            let input = node.inputs[0];
            let weights = node.inputs[1];
            let bias = node
                .inputs
                .get(2)
                .map(|bias| format!("Some(&{}[..])", name(*bias)))
                .unwrap_or_else(|| "None".to_string());
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::conv2d(&{}, &{}, &{}, &{}, {bias}, {}, {}, {}, {}, &{});",
                    name(input),
                    shape_literal(&graph.values[input.0].tensor.shape),
                    name(weights),
                    shape_literal(&graph.values[weights.0].tensor.shape),
                    shape_literal(&attribute_usizes(node, "strides", &[1, 1])),
                    shape_literal(&attribute_usizes(node, "pads", &[0, 0, 0, 0])),
                    shape_literal(&attribute_usizes(node, "dilations", &[1, 1])),
                    attribute_usizes(node, "groups", &[1])[0],
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
        }
        Operation::MaxPool2D | Operation::AveragePool2D => {
            let input = node.inputs[0];
            let kernel = attribute_usizes(node, "kernel", &[0, 0]);
            let pool = match node.operation {
                Operation::MaxPool2D => "Max",
                _ if matches!(
                    node.attributes.get("count_include_pad"),
                    Some(AttributeValue::Bool(true))
                ) =>
                {
                    "AverageIncludePad"
                }
                _ => "Average",
            };
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::pool2d(&{}, &{}, {}, {}, {}, g0_ir_kernels::Pool::{pool}, &{});",
                    name(input),
                    shape_literal(&graph.values[input.0].tensor.shape),
                    shape_literal(&kernel),
                    shape_literal(&attribute_usizes(node, "strides", &kernel)),
                    shape_literal(&attribute_usizes(node, "pads", &[0, 0, 0, 0])),
                    shape_literal(&graph.values[output.0].tensor.shape),
                )
                .expect("write to string");
        }
        Operation::BatchNorm2D => {
            let input = node.inputs[0];
            writeln!(
                    code,
                    "    let {output_name} = g0_ir_kernels::batch_norm2d(&{}, &{}, &{}, &{}, &{}, &{}, {});",
                    name(input),
                    shape_literal(&graph.values[input.0].tensor.shape),
                    name(node.inputs[1]),
                    name(node.inputs[2]),
                    name(node.inputs[3]),
                    name(node.inputs[4]),
                    epsilon_literal(graph, node),
                )
                .expect("write to string");
        }
        Operation::LayerNorm | Operation::RMSNorm => {
            let optional = |index: usize| {
                node.inputs
                    .get(index)
                    .map(|value| format!("Some(&{}[..])", name(*value)))
                    .unwrap_or_else(|| "None".to_string())
            };
            let group_size = element_count(&attribute_usizes(node, "normalized_shape", &[]));
            let epsilon = epsilon_literal(graph, node);
            if node.operation == Operation::LayerNorm {
                    writeln!(
                        code,
                        "    let {output_name} = g0_ir_kernels::layer_norm(&{}, {group_size}, {}, {}, {epsilon});",
                        name(node.inputs[0]),
                        optional(1),
                        optional(2),
                    )
                } else {
                    writeln!(
                        code,
                        "    let {output_name} = g0_ir_kernels::rms_norm(&{}, {group_size}, {}, {epsilon});",
                        name(node.inputs[0]),
                        optional(1),
                    )
                }
                .expect("write to string");
        }
    }
}
