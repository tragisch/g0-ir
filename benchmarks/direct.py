"""Emit a benchmark-only static sequence of calls to the reference kernels.

This supports the benchmark corpus, not the general G0-IR operation set.
Shapes, attributes, and value lifetimes are resolved before compilation.
"""
import json
import math

TYPES = {"float32": "f32", "int64": "i64", "int32": "i64", "bool": "bool"}
UNARY = {"ReLU": "relu", "Tanh": "tanh", "GELU": "gelu", "Neg": "neg",
         "Exp": "exp", "Sqrt": "sqrt", "Sigmoid": "sigmoid"}
BINARY = {"Add": "add", "Sub": "sub", "Mul": "mul", "Div": "div"}
COMPARE = {"Equal": "equal", "Less": "less", "Greater": "greater"}


def build_source(directory):
    graph = json.loads((directory / "optimized.json").read_text())
    values = {v["id"]: v for v in graph["values"]}
    nodes = [graph["nodes"][i] for i in json.loads((directory / "order.json").read_text())]
    last = {v: i for i, n in enumerate(nodes) for v in n["inputs"]}
    last.update({v: len(nodes) for v in graph["outputs"]})
    shapes = {v: x["tensor"]["shape"] for v, x in values.items()}
    dtypes = {v: x["tensor"]["dtype"] for v, x in values.items()}
    name = lambda v: f"v{v}"
    constants = [node["outputs"][0] for node in nodes if node["operation"] == "Constant"]
    variants = {"float32": "Float32", "int64": "Int64", "int32": "Int64", "bool": "Bool"}
    bindings = ", ".join(f"graph.values[{v}].data.as_ref().unwrap()" for v in constants)
    lines = ["use g0_ir::{kernels, TensorData};",
             "fn measure_direct(executor: &ReferenceExecutor, inputs: &[TensorValue], warm: usize, count: usize, batch: usize) {",
             "let graph = executor.graph();",
             f"measure_schedule(&[{bindings}], inputs, warm, count, batch);", "}",
             "#[inline(never)]",
             "fn measure_schedule(constants: &[&TensorData], inputs: &[TensorValue], warm: usize, count: usize, batch: usize) {"]
    for i, v in enumerate(constants):
        lines.append(f"let TensorData::{variants[dtypes[v]]}(c{v}) = constants[{i}] else {{ unreachable!() }};")
    state_pairs = graph.get("state", [])
    state_inputs = {pair["input"]: pair for pair in state_pairs}
    for pair in state_pairs:
        v = graph["inputs"][pair["input"]]
        rust_type = TYPES[dtypes[v]]
        zero = "false" if rust_type == "bool" else f"0 as {rust_type}"
        lines.append(f"let mut state{v} = std::collections::VecDeque::from(vec![vec![{zero}; {math.prod(shapes[v])}]; {pair.get('depth', 1)}]);")
    lines.append("measure(|| {")
    external_index = 0
    for i, v in enumerate(graph["inputs"]):
        rust_type = TYPES[dtypes[v]]
        if i in state_inputs:
            source = f"state{v}.front().unwrap().clone()"
        else:
            variant = {"float32": "F32", "int64": "I64", "int32": "I64", "bool": "Bool"}[dtypes[v]]
            source = f"{{ let TensorValue::{variant}(data) = &inputs[{external_index}] else {{ unreachable!() }}; data.clone() }}"
            external_index += 1
        lines.append(f"let {name(v)}: Vec<{rust_type}> = {source};")
    for i, node in enumerate(nodes):
        op, args, attr = node["operation"], node["inputs"], node["attributes"]
        v, = node["outputs"]
        if op == "Input":
            continue
        a = [f"&{name(x)}" for x in args]
        shape = [f"&{shapes[x]}" for x in args]
        out = f"&{shapes[v]}"
        dtype = dtypes[v]
        owns = len(args) == 1 and last[args[0]] == i
        axis = lambda rank: attr.get("axis", -1) % rank
        if op == "Constant":
            expr = f"c{v}.clone()"
        elif op in BINARY:
            kernel = BINARY[op]
            if dtype in ("int32", "int64"):
                kernel += "_i32" if dtype == "int32" else "_i64"
            expr = f"kernels::broadcast_binary({a[0]}, {shape[0]}, {a[1]}, {shape[1]}, {out}, kernels::{kernel} as fn(_, _) -> _)"
        elif op in COMPARE:
            expr = f"kernels::broadcast_map({a[0]}, {shape[0]}, {a[1]}, {shape[1]}, {out}, kernels::{COMPARE[op]} as fn(_, _) -> _)"
        elif op in UNARY:
            kernel = "gelu_exact" if op == "GELU" and attr.get("approximate") == "none" else UNARY[op]
            if owns:
                expr = f"{{ let mut x = {name(args[0])}; for x in &mut x {{ *x = kernels::{kernel}(*x); }} x }}"
            else:
                expr = f"kernels::unary({a[0]}, kernels::{kernel} as fn(_) -> _)"
        elif op in ("Reshape", "Squeeze", "Unsqueeze"):
            expr = name(args[0]) + ("" if owns else ".clone()")
        elif op == "MatMul":
            expr = f"kernels::matmul({a[0]}, {shape[0]}, {a[1]}, {shape[1]}, {out})"
        elif op == "Transpose":
            expr = f"kernels::transpose({a[0]}, {shape[0]}, &{attr['perm']}, {out})"
        elif op == "Expand":
            expr = f"kernels::expand({a[0]}, {shape[0]}, {out})"
        elif op == "Gather":
            expr = f"kernels::gather({a[0]}, {shape[0]}, {a[1]}, {axis(len(shapes[args[0]]))}).unwrap()"
        elif op == "Concat":
            parts = ", ".join(f"({x}.as_slice(), {s})" for x,s in zip(map(name,args),shape))
            expr = f"kernels::concat(&[{parts}], {axis(len(shapes[v]))}, {out})"
        elif op == "Slice":
            starts = attr["starts"]; axes = [x % len(shapes[args[0]]) for x in attr.get("axes", range(len(starts)))]; steps = attr.get("steps", [1]*len(starts))
            expr = f"kernels::slice({a[0]}, {shape[0]}, &kernels::slice_plan({shape[0]}, &{starts}, &{axes}, &{steps}), {out})"
        elif op == "Softmax":
            expr = f"kernels::softmax({a[0]}, {shape[0]}, {axis(len(shapes[args[0]]))})"
        elif op == "MaskedSoftmax":
            mask = attr.get("mask_value"); mask = "f32::NAN" if mask is None else f"{mask}f32"
            expr = f"kernels::masked_softmax({a[0]}, {shape[0]}, {axis(len(shapes[args[0]]))}, {mask})"
        elif op == "LayerNorm":
            scale = f"Some({a[1]})" if len(args)>1 else "None"; bias = f"Some({a[2]})" if len(args)>2 else "None"
            expr = f"kernels::layer_norm({a[0]}, {math.prod(attr['normalized_shape'])}, {scale}, {bias}, {attr.get('epsilon', 1e-5)}f32)"
        elif op == "Conv2D":
            bias = f"Some({a[2]})" if len(args)>2 else "None"
            expr = f"kernels::conv2d({a[0]}, {shape[0]}, {a[1]}, {shape[1]}, {bias}, {attr.get('strides',[1,1])}, {attr.get('pads',[0]*4)}, {attr.get('dilations',[1,1])}, {attr.get('groups',1)}, {out})"
        elif op == "MaxPool2D":
            expr = f"kernels::pool2d({a[0]}, {shape[0]}, {attr['kernel']}, {attr.get('strides',attr['kernel'])}, {attr.get('pads',[0]*4)}, kernels::Pool::Max, {out})"
        elif op == "Not":
            expr = f"{name(args[0])}.iter().map(|x| !*x).collect()"
        elif op == "Where":
            expr = f"kernels::where_select({a[0]}, {shape[0]}, {a[1]}, {shape[1]}, {a[2]}, {shape[2]}, {out})"
        elif op == "Cast":
            target = TYPES[dtype]; source = TYPES[dtypes[args[0]]]
            cast = ("*x" if target == source else "*x != 0.0" if target == "bool" and source == "f32" else "*x != 0" if target == "bool" else "u8::from(*x) as f32" if source == "bool" and target == "f32" else f"*x as {target}")
            expr = f"{name(args[0])}.iter().map(|x| {cast}).collect()"
        elif op == "ReduceMax":
            axes = [x % len(shapes[args[0]]) for x in attr['axes']]; keep = str(attr.get('keepdims',True)).lower()
            expr = f"kernels::reduce({a[0]}, {shape[0]}, &{axes}, {keep}, kernels::Reduction::Max).unwrap()"
        else:
            raise ValueError(f"unsupported direct benchmark operation {op}")
        lines.append(f"let {name(v)}: Vec<{TYPES[dtype]}> = {expr};")
        for x in dict.fromkeys(args):
            if last[x] == i and not (owns and op in (*UNARY, "Reshape", "Squeeze", "Unsqueeze")):
                lines.append(f"drop({name(x)});")
    state_outputs = {pair["output"] for pair in state_pairs}
    for pair in state_pairs:
        v = graph["inputs"][pair["input"]]; output = graph["outputs"][pair["output"]]
        lines.append(f"state{v}.pop_front(); state{v}.push_back({name(output)});")
    output, = [v for i,v in enumerate(graph["outputs"]) if i not in state_outputs]
    result = name(output) if dtypes[output] == "float32" else f"{name(output)}.into_iter().map(|b| u8::from(b) as f32).collect::<Vec<_>>()"
    lines.extend([result, "}, warm, count, batch);", "}"])
    path = directory / "direct.rs"
    path.write_text("\n".join(lines))
    return path
