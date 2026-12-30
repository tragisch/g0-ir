"""Import the declared ONNX inference subset into static or runtime G0-IR."""
import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh

from export_model import DTYPES, OPS

ONNX_TYPES = {v: k for k, v in DTYPES.items()}
IMPORT_OPS = {v: k for k, v in OPS.items()}


def import_graph(model):
    # torch.onnx.export writes IR 8; IR 8 to 10 read opset 18 alike.
    if model.ir_version not in (8, 9, 10) or [(x.domain, x.version) for x in model.opset_import] != [("", 18)]:
        raise ValueError("requires ONNX IR 8 to 10, standard domain, opset 18")
    if model.functions or model.training_info or model.graph.sparse_initializer:
        raise ValueError("functions, training and sparse initializers are unsupported")
    if any(n.op_type == "Scan" for n in model.graph.node):
        return import_scan(model)
    graph = onnx.shape_inference.infer_shapes(model, strict_mode=True).graph
    values, nodes, ids = [], [], {}
    types = {}
    symbols, dimensions, anonymous, shape_vectors = {}, {}, {}, {}
    for info in model.graph.input:
        for dim in info.type.tensor_type.shape.dim:
            if dim.HasField("dim_param") and dim.dim_param not in symbols:
                symbol = f"d{len(symbols)}"
                symbols[dim.dim_param] = symbol
                dimensions[symbol] = {}
    public = {v.name: v for v in (*model.graph.input, *model.graph.output)}
    public_outputs = {v.name for v in model.graph.output}
    reserved = {name for node in graph.node for name in (*node.input, *node.output)}
    reserved.update(v.name for v in (*graph.input, *graph.output, *graph.value_info, *graph.initializer))

    def describe(info):
        if not info.type.HasField("tensor_type"):
            raise ValueError(f"{info.name}: requires a dense tensor")
        t = info.type.tensor_type
        if t.elem_type not in ONNX_TYPES or not t.HasField("shape"):
            raise ValueError(f"{info.name}: unsupported tensor type or unknown rank")
        shape = []
        for d in t.shape.dim:
            if d.HasField("dim_value"):
                if d.dim_value < 0:
                    raise ValueError(f"{info.name}: negative dimension")
                shape.append(d.dim_value)
            elif d.HasField("dim_param"):
                if info.name in public and d.dim_param not in symbols:
                    raise ValueError(f"{info.name}: unbound public dimension {d.dim_param}")
                shape.append(symbols.get(d.dim_param))
            else:
                shape.append(None)
        return ONNX_TYPES[t.elem_type], shape

    for info in (*graph.input, *graph.output, *graph.value_info):
        types[info.name] = describe(public.get(info.name, info))
    dynamic = any(type(d) is not int for _, shape in types.values() for d in shape)
    initializers = {t.name: t for t in graph.initializer}
    if any(v.name in initializers for v in graph.input):
        raise ValueError("overridable initializers are unsupported")

    def emit(op, name, ins=(), attrs=None, data=None):
        if name in ids:
            raise ValueError(f"duplicate value {name}")
        if name not in types:
            raise ValueError(f"{name}: shape inference did not resolve the tensor")
        dtype, shape = types[name]
        i = len(values)
        ids[name] = i
        values.append({"id": i, "name": name, "producer": i,
                       "tensor": {"dtype": dtype, "shape": shape, "layout": None,
                                  "quantization": None, "name": name}, "data": data})
        nodes.append({"id": i, "name": name, "operation": op, "inputs": [ids[x] for x in ins],
                      "outputs": [i], "attributes": attrs or {}, "metadata": {}})

    def constant(name, tensor):
        if tensor.data_type not in ONNX_TYPES:
            raise ValueError(f"{name}: unsupported constant dtype")
        dtype = ONNX_TYPES[tensor.data_type]
        array = nh.to_array(tensor)
        if dtype == "float32" and not np.isfinite(array).all():
            raise ValueError(f"{name}: nonfinite inline constant")
        types[name] = dtype, list(array.shape)
        if dtype == "int64" and array.ndim <= 1:
            shape_vectors[name] = array.reshape(-1).tolist()
        emit("Constant", name, data={"kind": "inline", "storage_dtype": "int64" if dtype == "int32" else dtype,
                                     "values": array.reshape(-1).tolist()})

    def fresh(base, dtype, shape):
        name = base
        while name in reserved or name in ids:
            name += "_"
        types[name] = dtype, list(shape)
        reserved.add(name)
        return name

    for v in graph.input:
        emit("Input", v.name)
    for t in graph.initializer:
        constant(t.name, t)
    for node in graph.node:
        label = node.name or (node.output[0] if node.output else node.op_type)
        if node.domain or len(node.output) != 1:
            raise ValueError(f"{label}: unsupported domain or output arity")
        op, out = node.op_type, node.output[0]
        ins = list(node.input)
        if any(x not in ids for x in ins):
            raise ValueError(f"{label}: unresolved or optional input")
        attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
        allowed = {"Gemm": {"alpha", "beta", "transA", "transB"}, "Constant": {"value"},
                   "Conv": {"pads", "strides", "dilations", "group", "kernel_shape", "auto_pad"},
                   "Transpose": {"perm"}, "Softmax": {"axis"}, "Gather": {"axis"},
                   "Concat": {"axis"}, "Reshape": {"allowzero"},
                   "LayerNormalization": {"axis", "epsilon", "stash_type"}}.get(op, set())
        if attrs.keys() - allowed:
            raise ValueError(f"{label}: unsupported attributes {sorted(attrs.keys() - allowed)}")
        if op == "Constant":
            if set(attrs) != {"value"} or not isinstance(attrs["value"], onnx.TensorProto):
                raise ValueError(f"{label}: unsupported Constant form")
            constant(out, attrs["value"])
            continue
        if op == "Shape":
            target = []
            for axis, dim in enumerate(types[ins[0]][1]):
                if dim is None:
                    if ins[0] not in {v.name for v in graph.input}:
                        raise ValueError(f"{label}: unknown intermediate shape extent")
                    source = {"value": ids[ins[0]], "axis": axis}
                    symbol = next((name for name, binding in anonymous.items() if binding == source), None)
                    if symbol is None:
                        symbol = f"u{len(anonymous)}"
                        anonymous[symbol] = source
                        dimensions[symbol] = {}
                    dim = symbol
                target.append(dim)
            types[out] = "int64", [len(target)]
            shape_vectors[out] = target
            emit("Constant", out, data={"kind": "inline", "storage_dtype": "int64", "values": target})
            continue
        if op == "Gather" and all(x in shape_vectors for x in ins) and attrs.get("axis", 0) in (0, -1):
            if all(type(i) is int for i in shape_vectors[ins[1]]):
                shape_vectors[out] = [shape_vectors[ins[0]][i] for i in shape_vectors[ins[1]]]
        elif (op == "Unsqueeze" and len(ins) == 2 and all(x in shape_vectors for x in ins)
              and types[ins[0]][1] == []):
            # torch.onnx.export turns each extent into a one-element vector
            # before Concat builds a Reshape target. Shape inference already
            # rejects axes other than 0 and -1 for a scalar.
            types[out] = "int64", [1]
            shape_vectors[out] = shape_vectors[ins[0]]
            emit("Constant", out, data={"kind": "inline", "storage_dtype": "int64", "values": shape_vectors[out]})
            continue
        elif op == "Concat" and all(x in shape_vectors for x in ins) and attrs.get("axis") in (0, -1):
            shape_vectors[out] = [item for x in ins for item in shape_vectors[x]]
        elif op in ("Add", "Sub", "Mul") and all(x in shape_vectors for x in ins):
            left, right = (shape_vectors[x] for x in ins)
            if len(left) == len(right) == 1 and any(isinstance(v, str) for v in left + right):
                a, b = map(str, left + right)
                operator = {"Add": "+", "Sub": "-", "Mul": "*"}[op]
                if (a.startswith("-") or b.startswith("-")
                        or op == "Mul" and any(c in a + b for c in "+-")
                        or op == "Sub" and any(c in b for c in "+-")):
                    raise ValueError(f"{label}: unsupported compound shape arithmetic")
                target = [a + operator + b]
                shape_vectors[out] = target
                emit("Constant", out, data={"kind": "inline", "storage_dtype": "int64", "values": target})
                continue
        if op == "Gemm":
            if (len(ins) not in (2, 3) or attrs.get("alpha", 1) != 1 or attrs.get("beta", 1) != 1
                    or attrs.get("transA", 0) != 0 or attrs.get("transB", 0) not in (0, 1)
                    or any(types[x][0] != "float32" for x in ins)
                    or any(len(types[x][1]) != 2 for x in ins[:2])):
                raise ValueError(f"{label}: unsupported Gemm variant")
            a, b = ins[:2]
            if attrs.get("transB", 0):
                b = fresh(out + "_weight_transposed", "float32", types[b][1][::-1])
                emit("Transpose", b, [ins[1]], {"perm": [1, 0]})
            product = out if len(ins) == 2 else fresh(out + "_product", "float32", [types[a][1][0], types[b][1][1]])
            emit("MatMul", product, [a, b])
            if len(ins) == 3:
                emit("Add", out, [product, ins[2]])
            continue
        if op == "Identity":
            if ins[0] in shape_vectors:
                shape_vectors[out] = shape_vectors[ins[0]]
            if out not in public_outputs:
                ids[out] = ids[ins[0]]
                continue
            # The optimizer removes identity Reshapes, potentially aliasing a
            # named output to its input. Preserve the distinct public value.
            condition = fresh(out + "_identity_condition", "bool", [])
            emit("Constant", condition, data={"kind": "inline", "storage_dtype": "bool", "values": [True]})
            emit("Where", out, [condition, ins[0], ins[0]])
            continue
        if op == "Relu":
            if len(ins) != 1 or types[ins[0]][0] != "float32":
                raise ValueError(f"{label}: Relu requires a float32 input")
            # ONNX preserves a NaN input. Selecting zero only for negative
            # elements retains that behavior in the existing IR.
            zero = fresh(out + "_relu_zero", "float32", [])
            emit("Constant", zero, data={"kind": "inline", "storage_dtype": "float32", "values": [0.0]})
            condition = fresh(out + "_relu_negative", "bool", types[ins[0]][1])
            emit("Less", condition, [ins[0], zero])
            emit("Where", out, [condition, zero, ins[0]])
            continue
        if op == "LayerNormalization":
            # Normalizes the trailing axes from `axis` with float32 statistics,
            # as G0-IR LayerNorm does; scale and bias cover exactly those axes.
            shape = types[ins[0]][1]
            axis = attrs.get("axis", -1)
            axis = axis + len(shape) if axis < 0 else axis
            normalized = shape[axis:] if 0 <= axis < len(shape) else []
            if (attrs.get("stash_type", 1) != 1):
                raise ValueError(f"{label}: LayerNormalization requires stash_type 1")
            if (len(ins) not in (2, 3) or not normalized
                    or any(type(d) is not int for d in normalized)
                    or any(types[x][0] != "float32" for x in ins)
                    or any(types[x][1] != normalized for x in ins[1:])):
                raise ValueError(f"{label}: LayerNormalization requires float32 operands, fixed "
                                 "normalized extents and scale and bias of exactly those extents")
            emit("LayerNorm", out, ins, {"normalized_shape": normalized,
                                        "epsilon": float(attrs.get("epsilon", 1e-5))})
            continue
        if op == "Div":
            if len(ins) != 2 or any(types[x][0] != "float32" for x in ins):
                raise ValueError(f"{label}: Div requires float32 inputs")
            emit("Div", out, ins)
            continue
        if op not in IMPORT_OPS:
            raise ValueError(f"{label}: unsupported ONNX operation {op}")
        mapped = IMPORT_OPS[op]
        dtypes = [types[x][0] for x in ins]
        if mapped in ("MatMul", "ReLU", "Conv2D", "Transpose", "Softmax", "Mul", "Tanh") and any(d != "float32" for d in dtypes):
            raise ValueError(f"{label}: {op} requires float32 inputs")
        if mapped == "Add" and any(d not in ("float32", "int32", "int64") for d in dtypes):
            raise ValueError(f"{label}: unsupported Add dtype")
        if mapped == "Equal" and any(d not in ("int32", "int64", "bool") for d in dtypes):
            raise ValueError(f"{label}: unsupported Equal dtype")
        if mapped in ("Less", "Greater") and any(d != "float32" for d in dtypes):
            raise ValueError(f"{label}: {op} requires float32 inputs")
        if op == "MatMul" and any(len(types[x][1]) < 2 for x in ins):
            raise ValueError(f"{label}: requires rank >= 2")
        if op == "Conv":
            if len(types[ins[0]][1]) != 4 or len(types[ins[1]][1]) != 4 or attrs.pop("auto_pad", b"NOTSET") != b"NOTSET":
                raise ValueError(f"{label}: requires explicit 2D convolution")
            kernel = types[ins[1]][1][2:]
            if attrs.pop("kernel_shape", kernel) != kernel:
                raise ValueError(f"{label}: kernel shape differs from weights")
            attrs["groups"] = attrs.pop("group", 1)
        elif op == "Transpose":
            attrs.setdefault("perm", list(reversed(range(len(types[ins[0]][1])))))
        elif op in ("Softmax", "Gather"):
            attrs.setdefault("axis", -1 if op == "Softmax" else 0)
        elif op == "Reshape":
            if ins[1] not in shape_vectors:
                raise ValueError(f"{label}: data-dependent runtime shape computation is unsupported")
            target = shape_vectors[ins[1]]
            ins = ins[:1]
            attrs = ({"shape": target, "reshape_mode": "literal_zero" if attrs.get("allowzero") else "copy_zero"}
                     if dynamic else {"shape": types[out][1]})
        emit(mapped, out, ins, attrs)
    # Shape vectors become Reshape attributes; the shape computations that
    # held them and are read by no remaining node are left out.
    alive = {n["id"] for n in nodes}
    while True:
        used = {i for n in nodes if n["id"] in alive for i in n["inputs"]}
        used |= {ids[v.name] for v in graph.output}
        dead = {n["id"] for n in nodes
                if n["id"] in alive and n["id"] not in used and n["name"] in shape_vectors}
        if not dead:
            break
        alive -= dead
    kept = sorted(alive)
    renumber = {old: new for new, old in enumerate(kept)}
    values = [dict(values[i], id=renumber[i], producer=renumber[i]) for i in kept]
    nodes = [dict(nodes[i], id=renumber[i], inputs=[renumber[x] for x in nodes[i]["inputs"]],
                  outputs=[renumber[i]]) for i in kept]
    ids = {name: renumber[i] for name, i in ids.items() if i in renumber}
    anonymous = {k: dict(v, value=renumber[v["value"]]) for k, v in anonymous.items()}
    result = {"format_version": 4, "opset_version": 5, "name": graph.name or "onnx",
            "metadata": {}, "inputs": [ids[v.name] for v in graph.input],
            "outputs": [ids[v.name] for v in graph.output], "values": values, "nodes": nodes}
    if dynamic:
        return {"runtime_version": 1, "graph": result, "dimensions": dimensions,
                "anonymous_sources": anonymous, "onnx_symbol_names": {v: k for k, v in symbols.items()}}
    return result


def import_scan(model):
    graph = model.graph
    if len(graph.node) != 1 or graph.initializer:
        raise ValueError('Scan profile requires one top-level region and body-owned constants')
    node = graph.node[0]
    inputs = [v.name for v in graph.input]
    outputs = [v.name for v in graph.output]
    if node.domain or len(inputs) != 2 or len(outputs) != 2 or list(node.input) != inputs or list(node.output) != outputs:
        raise ValueError('Scan requires two ordered public inputs and outputs')
    attrs = {a.name: h.get_attribute_value(a) for a in node.attribute}
    body = attrs.pop('body', None)
    if attrs.pop('num_scan_inputs', None) != 1 or body is None:
        raise ValueError('Scan requires one carry and one scan input')
    for key in ('scan_input_axes', 'scan_output_axes', 'scan_input_directions', 'scan_output_directions'):
        if list(attrs.pop(key, [0])) != [0]:
            raise ValueError(f'Scan unsupported {key}; requires forward axis 0')
    if attrs:
        raise ValueError(f'Scan unsupported attributes {sorted(attrs)}')
    if any(n.op_type in ('Scan', 'If', 'Loop') for n in body.node):
        raise ValueError('nested Scan regions are unsupported')
    region_model = h.make_model(body, ir_version=10, opset_imports=[h.make_opsetid('', 18)])
    region = import_graph(region_model)
    if region.get('runtime_version') or len(region['inputs']) != 2 or len(region['outputs']) != 2:
        raise ValueError('Scan body requires a concrete two-input, two-output graph')

    def shape(info):
        t = info.type.tensor_type
        if not info.type.HasField('tensor_type') or t.elem_type != onnx.TensorProto.FLOAT or not t.HasField('shape'):
            raise ValueError(f'Scan port {info.name}: requires a fixed-rank float32 tensor')
        return [d.dim_value if d.HasField('dim_value') else d.dim_param if d.HasField('dim_param') else None for d in t.shape.dim]

    state, sequence, final_state, result = map(shape, (*graph.input, *graph.output))
    if not sequence or not result or sequence[0] != result[0]:
        raise ValueError('Scan sequence and output length annotations must match')
    body_shapes = [region['values'][i]['tensor']['shape'] for i in region['inputs'] + region['outputs']]
    if [state, sequence[1:], final_state, result[1:]] != body_shapes or state != final_state:
        raise ValueError('Scan carry or element shape does not match the body signature')
    return {'runtime_version': 2, 'name': graph.name or 'scan', 'inputs': inputs,
            'outputs': outputs, 'length': sequence[0], 'body': region}
