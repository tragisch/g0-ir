"""G0-IR to ONNX lowering for the declared inference profile."""
from collections import defaultdict, deque
import re

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

DTYPES = {"float32": T.FLOAT, "int32": T.INT32, "int64": T.INT64, "bool": T.BOOL}
NUMPY_TYPES = {"float32": np.float32, "int32": np.int32, "int64": np.int64, "bool": np.bool_}
OPS = {"MatMul": "MatMul", "Add": "Add", "Mul": "Mul", "ReLU": "Relu",
       "Conv2D": "Conv", "Transpose": "Transpose", "Softmax": "Softmax",
       "Equal": "Equal", "Less": "Less", "Greater": "Greater",
       "Gather": "Gather", "Concat": "Concat", "Reshape": "Reshape",
       "Where": "Where", "Tanh": "Tanh", "Div": "Div", "LayerNorm": "LayerNormalization"}


def capabilities():
    return {"profile_version": 1, "backend": "onnx",
            "g0_ir": {"format_versions": [4], "opset_versions": [1, 2, 3, 4, 5], "runtime_versions": [1, 2]},
            "dtypes": list(DTYPES), "supports_quantization": False,
            "supports_external_weights": False, "supports_multiple_outputs": True,
            "requires_constant_data": True,
            "operations": [{"name": name} for name in ("Input", "Constant", *OPS)]}


def export_graph(graph):
    if graph.get("runtime_version") == 2:
        return export_scan(graph)
    runtime = graph if "runtime_version" in graph else None
    dimensions, symbols, sources = {}, {}, {}
    if runtime:
        if runtime["runtime_version"] != 1:
            raise ValueError("unsupported runtime version")
        graph = runtime["graph"]
        dimensions = runtime["dimensions"]
        symbols = runtime.get("onnx_symbol_names", {})
        if any(bounds.get("min", 0) != 0 or "max" in bounds for bounds in dimensions.values()):
            raise ValueError("ONNX cannot represent runtime dimension bounds")
        for symbol, source in runtime.get("anonymous_sources", {}).items():
            sources[symbol] = source["value"], source["axis"]
    if graph["format_version"] != 4 or graph["opset_version"] not in range(1, 6):
        raise ValueError("unsupported G0-IR version")
    if graph.get("state"):
        raise ValueError("recurrent state requires ONNX control-flow support")
    values = {v["id"]: v for v in graph["values"]}
    public = set(graph["inputs"] + graph["outputs"])
    names = {i: v.get("name") or (str(i) if i in graph["inputs"] else f"v{i}")
             for i, v in values.items() if i in public}
    if len(set(names.values())) != len(names) or len(set(graph["outputs"])) != len(graph["outputs"]):
        raise ValueError("duplicate public ONNX port names or outputs")
    used = set(names.values())

    def unique(base):
        name = base
        while name in used:
            name += "_"
        used.add(name)
        return name

    for i in values:
        if i not in names:
            names[i] = unique(f"v{i}")
    for i in graph["inputs"]:
        for axis, d in enumerate(values[i]["tensor"]["shape"]):
            if isinstance(d, str) and d in dimensions:
                sources.setdefault(d, (i, axis))

    def info(i):
        t = values[i]["tensor"]
        if t["dtype"] not in DTYPES or t.get("quantization") is not None:
            raise ValueError(f"unsupported tensor type for {names[i]}")
        shape = []
        for d in t["shape"]:
            if type(d) is int and d >= 0:
                shape.append(d)
            elif runtime and d is None:
                shape.append(None)
            elif runtime and isinstance(d, str) and d in dimensions:
                if d in runtime.get("anonymous_sources", {}):
                    raise ValueError(f"anonymous extent used as a named dimension for {names[i]}")
                shape.append(symbols.get(d, d))
            elif runtime and i not in public:
                shape.append(None)
            else:
                raise ValueError(f"unsupported shape constraint for {names[i]}")
        return h.make_tensor_value_info(names[i], DTYPES[t["dtype"]], shape)

    for i in values:
        info(i)
    nodes, initializers = [], []
    shape_names, extent_names = {}, {}

    def literal(items):
        name = unique("shape_literal")
        initializers.append(nh.from_array(np.asarray(items, dtype=np.int64), name))
        return name

    def binary(op, a, b):
        name = unique("shape_expression")
        nodes.append(h.make_node(op, [a, b], [name]))
        return name

    def factor(value):
        if value.isdigit():
            return literal([int(value)])
        if value not in sources:
            raise ValueError(f"unbound shape expression symbol {value}")
        if value not in extent_names:
            i, axis = sources[value]
            if i not in shape_names:
                shape_names[i] = unique("input_shape")
                nodes.append(h.make_node("Shape", [names[i]], [shape_names[i]]))
            name = unique("input_extent")
            nodes.append(h.make_node("Gather", [shape_names[i], literal([axis])], [name], axis=0))
            extent_names[value] = name
        return extent_names[value]

    def expression(value):
        if type(value) is int:
            return literal([value])
        parts = re.split(r"([+-])", value)
        result = None
        for k in range(0, len(parts), 2):
            factors = [factor(x.strip()) for x in parts[k].split("*")]
            term = factors[0]
            for other in factors[1:]:
                term = binary("Mul", term, other)
            result = term if result is None else binary("Add" if parts[k-1] == "+" else "Sub", result, term)
        return result

    def shape_vector(items, output=None):
        if all(type(item) is int for item in items):
            name = literal(items)
            if output is not None:
                nodes.append(h.make_node("Identity", [name], [output]))
                return output
            return name
        names = [expression(item) for item in items]
        result = output or unique("shape_vector")
        nodes.append(h.make_node("Concat", names, [result], axis=0))
        return result
    consumers = defaultdict(list)
    remaining = {}
    ready = deque()
    for node in graph["nodes"]:
        dependencies = set(node["inputs"])
        remaining[node["id"]] = len(dependencies)
        for i in dependencies:
            consumers[i].append(node)
        if not dependencies:
            ready.append(node)
    processed = 0
    while ready:
        node = ready.popleft()
        processed += 1
        op = node["operation"]
        ins, outs = node["inputs"], node["outputs"]
        label = node.get("name") or str(node["id"])
        if len(outs) != 1:
            raise ValueError(f"{label}: unsupported output arity")
        if op == "Input":
            if outs[0] not in graph["inputs"]:
                raise ValueError(f"{label}: non-public Input")
        elif op == "Constant":
            v = values[outs[0]]
            t, data = v["tensor"], v.get("data")
            storage = "int64" if t["dtype"] == "int32" else t["dtype"]
            if not data or data["kind"] != "inline" or data["storage_dtype"] != storage:
                raise ValueError(f"{label}: requires resolved dense inline weights")
            if runtime and any(isinstance(v, str) for v in data["values"]):
                if t["dtype"] != "int64" or t["shape"] != [len(data["values"])]:
                    raise ValueError(f"{label}: requires a rank-one int64 shape vector")
                shape_vector(data["values"], names[outs[0]])
            else:
                a = np.asarray(data["values"], dtype=NUMPY_TYPES[t["dtype"]]).reshape(t["shape"])
                initializers.append(nh.from_array(a, names[outs[0]]))
        elif op in OPS:
            attrs = dict(node.get("attributes", {}))
            dtypes = [values[i]["tensor"]["dtype"] for i in ins]
            inputs = [names[i] for i in ins]
            if op in ("MatMul", "ReLU", "Conv2D", "Transpose", "Softmax", "Mul", "Tanh", "Div", "LayerNorm") and any(d != "float32" for d in dtypes):
                raise ValueError(f"{label}: {op} requires float32 inputs")
            if op == "Add" and any(d not in ("float32", "int32", "int64") for d in dtypes):
                raise ValueError(f"{label}: unsupported Add dtype")
            if op == "Equal" and any(d not in ("int32", "int64", "bool") for d in dtypes):
                raise ValueError(f"{label}: unsupported Equal dtype")
            if op in ("Less", "Greater") and any(d != "float32" for d in dtypes):
                raise ValueError(f"{label}: {op} requires float32 inputs")
            if op == "Conv2D":
                attrs["group"] = attrs.pop("groups", 1)
            elif op == "Reshape":
                inputs.append(shape_vector(attrs.pop("shape")))
                attrs["allowzero"] = int(attrs.pop("reshape_mode", "literal_zero") == "literal_zero")
            elif op == "Softmax":
                attrs.setdefault("axis", -1)
            elif op == "LayerNorm":
                normalized = attrs.pop("normalized_shape")
                attrs = {"axis": -len(normalized), "epsilon": float(attrs.pop("epsilon", 1e-5)), "stash_type": 1}
                if len(inputs) == 1:
                    # ONNX requires a scale; G0-IR's is optional.
                    scale = unique("layer_norm_scale")
                    initializers.append(nh.from_array(np.ones(normalized, dtype=np.float32), scale))
                    inputs.append(scale)
            if op == "ReLU":
                # G0-IR's floating maximum ignores NaN. ONNX Relu propagates it.
                zero = unique("relu_zero")
                condition = unique("relu_positive")
                initializers.append(nh.from_array(np.asarray(0, dtype=np.float32), zero))
                nodes.append(h.make_node("Greater", [inputs[0], zero], [condition]))
                nodes.append(h.make_node("Where", [condition, inputs[0], zero], [names[outs[0]]], name=label))
            else:
                nodes.append(h.make_node(OPS[op], inputs, [names[outs[0]]], name=label, **attrs))
        else:
            raise ValueError(f"{label}: unsupported operation {op}")
        for i in outs:
            for consumer in consumers[i]:
                key = consumer["id"]
                remaining[key] -= 1
                if remaining[key] == 0:
                    ready.append(consumer)
    if processed != len(graph["nodes"]):
        raise ValueError("graph contains a cycle or unresolved input")
    proto = h.make_graph(nodes, graph.get("name") or "g0-ir", [info(i) for i in graph["inputs"]],
                         [info(i) for i in graph["outputs"]], initializers,
                         value_info=[info(i) for i in values if i not in public])
    return h.make_model(proto, ir_version=10, opset_imports=[h.make_opsetid("", 18)], producer_name="g0-ir")


def export_scan(program):
    region = program['body']
    if region.get('runtime_version') or region.get('state'):
        raise ValueError('Scan body must be an acyclic concrete graph')
    body = export_graph(region).graph
    if len(body.input) != 2 or len(body.output) != 2:
        raise ValueError('Scan body must have two inputs and two outputs')
    if len(program['inputs']) != 2 or len(program['outputs']) != 2:
        raise ValueError('Scan program requires two public inputs and outputs')
    length = program['length']

    def port(name, descriptor, sequence):
        t = descriptor.type.tensor_type
        if t.elem_type != T.FLOAT or any(not d.HasField('dim_value') for d in t.shape.dim):
            raise ValueError('Scan body requires concrete float32 ports')
        shape = [d.dim_value for d in t.shape.dim]
        return h.make_tensor_value_info(name, T.FLOAT, [length] + shape if sequence else shape)

    inputs = [port(name, v, i == 1) for i, (name, v) in enumerate(zip(program['inputs'], body.input, strict=True))]
    outputs = [port(name, v, i == 1) for i, (name, v) in enumerate(zip(program['outputs'], body.output, strict=True))]
    node = h.make_node('Scan', program['inputs'], program['outputs'], body=body, num_scan_inputs=1)
    graph = h.make_graph([node], program.get('name') or 'scan', inputs, outputs)
    return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid('', 18)], producer_name='g0-ir')
