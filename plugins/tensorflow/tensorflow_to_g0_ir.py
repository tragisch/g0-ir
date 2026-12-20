"""Convert TensorFlow inference signatures to static G0-IR graphs."""

import json
import sys
from pathlib import Path

import numpy as np
import tensorflow as tf

if tf.__version__ != "2.22.0":
    raise RuntimeError(f"TensorFlow importer requires tensorflow==2.22.0, found {tf.__version__}")

from tensorflow.python.framework.convert_to_constants import convert_variables_to_constants_v2

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g0_ir_frontend import DEFAULT_EXTERNAL_THRESHOLD, GraphBuilder, write_weight_package


class UnsupportedOperation(ValueError):
    """The TensorFlow computation cannot be represented by this importer."""


DIRECT = {
    "Add": "Add", "AddV2": "Add", "Sub": "Sub", "Mul": "Mul", "RealDiv": "Div",
    "Neg": "Neg", "Exp": "Exp", "Sqrt": "Sqrt", "Log": "Log", "Erf": "Erf",
    "Abs": "Abs", "Sin": "Sin", "Cos": "Cos", "Pow": "Pow",
    "Minimum": "Min", "Maximum": "Max", "Relu": "ReLU", "Sigmoid": "Sigmoid",
    "Tanh": "Tanh", "Softmax": "Softmax", "Equal": "Equal", "Greater": "Greater",
    "SelectV2": "Where",
}
REDUCTIONS = {"Mean": "ReduceMean", "Sum": "ReduceSum", "Max": "ReduceMax", "Min": "ReduceMin"}
INTEGER_OPS = {
    "Identity", "IdentityN", "StopGradient", "Snapshot", "Const", "Fill", "Cast",
    "Reshape", "Squeeze", "ExpandDims", "BroadcastTo", "Transpose",
    "Add", "AddV2", "Sub", "Mul", "Gather", "GatherV2",
}


def shape(tensor):
    if not tensor.shape.is_fully_defined():
        raise UnsupportedOperation(f"{tensor.name}: unresolved shape {tensor.shape}, supply a fixed input shape")
    return tensor.shape.as_list()


def _ordered(keys, prefix):
    # TensorFlow flattens dicts lexicographically. Recover positional order
    # for the numbered signatures produced by g0-ir-tensorflow.
    numbered = [f"{prefix}_{i}" for i in range(len(keys))]
    return numbered if set(keys) == set(numbered) else sorted(keys)


class Converter(GraphBuilder):
    def __init__(self, function, weights_path, threshold):
        super().__init__()
        # Freeze variables and inline the call wrappers around SavedModel signatures.
        self.frozen = convert_variables_to_constants_v2(function, lower_control_flow=False)
        original_outputs = tf.nest.flatten(function.structured_outputs)
        if [t.name for t in original_outputs] != [t.name for t in function.outputs]:
            raise UnsupportedOperation("structured TensorFlow outputs do not match function outputs")
        try:
            self.structured_outputs = tf.nest.pack_sequence_as(function.structured_outputs, self.frozen.outputs)
        except (TypeError, ValueError) as error:
            raise UnsupportedOperation("frozen TensorFlow outputs do not match output structure") from error
        self.weights_path = weights_path
        self.threshold = threshold
        self.entries = {}
        self.ids = {}
        for op in self.frozen.graph.get_operations():
            if op.op_def.is_stateful and op.type != "Placeholder":
                raise UnsupportedOperation(f"{op.name}: stateful operation {op.type}")

    def constant(self, name, data, dtype="float32"):
        data = np.asarray(data, dtype=np.dtype(dtype).newbyteorder("<"))
        if not np.isfinite(data).all():
            raise UnsupportedOperation(f"{name}: non-finite float32 constant")
        idx = self.add("Constant", [], name, data.shape, dtype)
        value = self.values[idx]
        if dtype == "float32" and self.weights_path and data.size >= self.threshold:
            self.entries[idx] = (value["name"], "float32", data.size, data.tobytes())
        else:
            # G0-IR stores both integer widths inline as signed 64-bit values.
            value["data"] = {"kind": "inline", "storage_dtype": "float32" if dtype == "float32" else "int64",
                             "values": data.reshape(-1).tolist()}
        return idx

    def static(self, tensor):
        data = tf.get_static_value(tensor)
        if data is not None:
            return np.asarray(data)
        # A SavedModel wrapper adds control edges even to constants. Evaluate
        # only the stateless data dependencies, without feeding any inputs.
        graph = self.frozen.graph.as_graph_def()
        for node in graph.node:
            node.input[:] = [name for name in node.input if not name.startswith("^")]

        def evaluate():
            return tf.graph_util.import_graph_def(graph, name="", return_elements=[tensor.name])[0]

        try:
            return tf.function(evaluate, autograph=False)().numpy()
        except (ValueError, tf.errors.OpError) as error:
            raise UnsupportedOperation(f"{tensor.name}: expected a constant") from error

    def transpose(self, idx, perm, name):
        dims = [self.shape_of(idx)[i] for i in perm]
        return self.add("Transpose", [idx], name, dims, self.dtype_of(idx), {"perm": perm})

    def value(self, tensor):
        if tensor.name not in self.ids:
            if tensor.dtype in (tf.int32, tf.int64):
                if tensor.op.type not in INTEGER_OPS:
                    raise UnsupportedOperation(f"{tensor.name}: unsupported integer operation {tensor.op.type}")
            elif tensor.dtype != tf.float32 and tensor.op.type not in ("Equal", "Greater", "All"):
                raise UnsupportedOperation(f"{tensor.name}: unsupported dtype {tensor.dtype.name}")
            self.ids[tensor.name] = self.lower(tensor)
        return self.ids[tensor.name]

    def lower(self, tensor):
        op = tensor.op
        kind, name, args = op.type, op.name, op.inputs
        dims = shape(tensor)

        def emit(operation, inputs, **attrs):
            return self.add(operation, inputs, name, dims, tensor.dtype.name, attrs)

        if kind in ("Identity", "StopGradient", "Snapshot"):
            return self.value(args[0])
        if kind == "IdentityN":
            return self.value(args[tensor.value_index])
        if kind in ("Const", "ScatterNd", "Fill", "Cast"):
            return self.constant(name, self.static(tensor), tensor.dtype.name)
        if kind in DIRECT:
            return emit(DIRECT[kind], [self.value(t) for t in args])
        if kind in ("MatMul", "BatchMatMul", "BatchMatMulV2"):
            operands = []
            for t, flag in zip(args, ("transpose_a", "transpose_b") if kind == "MatMul" else ("adj_x", "adj_y")):
                idx = self.value(t)
                if op.get_attr(flag):
                    perm = list(range(len(shape(t))))
                    perm[-2:] = perm[-2:][::-1]
                    idx = self.transpose(idx, perm, name + "/" + flag)
                operands.append(idx)
            return emit("MatMul", operands)
        if kind == "BiasAdd":
            x, bias = map(self.value, args)
            if op.get_attr("data_format") == b"NCHW":
                target = [1, dims[1]] + [1] * (len(dims) - 2)
                bias = self.add("Reshape", [bias], name + "/bias", target, "float32", {"shape": target})
            return emit("Add", [x, bias])
        if kind in ("Reshape", "Squeeze", "ExpandDims", "BroadcastTo"):
            return emit("Expand" if kind == "BroadcastTo" else "Reshape", [self.value(args[0])], shape=dims)
        if kind == "Transpose":
            return self.transpose(self.value(args[0]), self.static(args[1]).tolist(), name)
        if kind in ("Gather", "GatherV2"):
            if kind == "GatherV2" and op.get_attr("batch_dims") != 0:
                raise UnsupportedOperation(f"{name}: Gather requires batch_dims=0")
            axis = int(self.static(args[2]).item()) if kind == "GatherV2" else 0
            table, indices = args[:2]
            if indices.dtype not in (tf.int32, tf.int64):
                raise UnsupportedOperation(f"{name}: unsupported index dtype {indices.dtype.name}")
            # Undo the backend's single negative-index wrap on SavedModel reimport.
            # Leaving it in the graph would wrap invalid indices a second time.
            if indices.op.type == "SelectV2":
                test, shifted, raw = indices.op.inputs
                if (test.op.type == "Less" and shifted.op.type == "AddV2"
                        and test.op.inputs[0] is raw and shifted.op.inputs[0] is raw
                        and np.array_equal(tf.get_static_value(test.op.inputs[1]), 0)
                        and np.array_equal(tf.get_static_value(shifted.op.inputs[1]), shape(table)[axis])):
                    indices = raw
            return emit("Gather", [self.value(table), self.value(indices)], axis=axis)
        if kind in REDUCTIONS:
            axes = self.static(args[1]).reshape(-1).tolist()
            if not axes:
                return self.value(args[0])
            return emit(REDUCTIONS[kind], [self.value(args[0])], axes=axes, keepdims=op.get_attr("keep_dims"))
        if kind == "All":
            # G0-IR reductions operate on numbers. The minimum of a 0/1
            # mask is 1 exactly when every element is true.
            axes = self.static(args[1]).reshape(-1).tolist()
            mask = self.add("Cast", [self.value(args[0])], name + "/mask", shape(args[0]),
                            "float32", {"to": "float32"})
            low = self.add("ReduceMin", [mask], name + "/min", dims, "float32",
                           {"axes": axes, "keepdims": op.get_attr("keep_dims")})
            return emit("Cast", [low], to="bool")
        if kind == "Relu6":
            return emit("Clip", [self.value(args[0])], min=0.0, max=6.0)
        if kind == "Square":
            return emit("Mul", [self.value(args[0])] * 2)
        if kind == "Erfc":
            erf = self.add("Erf", [self.value(args[0])], name + "/erf", dims, "float32")
            return emit("Sub", [self.constant(name + "/one", 1.0), erf])
        if kind in ("Rsqrt", "Reciprocal"):
            x = self.value(args[0])
            if kind == "Rsqrt":
                x = self.add("Sqrt", [x], name + "/sqrt", dims, "float32")
            return emit("Div", [self.constant(name + "/one", 1.0), x])
        if kind == "SquaredDifference":
            delta = self.add("Sub", list(map(self.value, args)), name + "/diff", dims, "float32")
            return emit("Mul", [delta, delta])
        if kind == "ConcatV2":
            return emit("Concat", list(map(self.value, args[:-1])), axis=int(self.static(args[-1])))
        if kind == "Split":
            axis = int(self.static(args[0])) % len(dims)
            start = tensor.value_index * dims[axis]
            return emit("Slice", [self.value(args[1])], axes=[axis], starts=[start], ends=[start + dims[axis]])
        if kind in ("Pad", "PadV2"):
            pads = self.static(args[1])
            value = float(self.static(args[2])) if kind == "PadV2" else 0.0
            if not np.isfinite(value):
                raise UnsupportedOperation(f"{name}: non-finite padding outside MaxPool")
            return emit("Pad", [self.value(args[0])], pads=pads.T.flatten().tolist(), value=value)
        if kind in ("Conv2D", "AvgPool", "MaxPool"):
            return self.spatial(tensor)
        raise UnsupportedOperation(f"{name}: unsupported TensorFlow operation {kind}")

    def spatial(self, tensor):
        op = tensor.op
        source = op.inputs[0]
        fmt = op.get_attr("data_format").decode()
        if fmt not in ("NHWC", "NCHW"):
            raise UnsupportedOperation(f"{op.name}: unsupported layout {fmt}")
        nhwc = fmt == "NHWC"
        spatial = [fmt.index("H"), fmt.index("W")]

        def pair(attribute):
            values = op.get_attr(attribute)
            if values[0] != 1 or values[fmt.index("C")] != 1:
                raise UnsupportedOperation(f"{op.name}: non-spatial {attribute}")
            return [values[i] for i in spatial]

        strides = pair("strides")
        if op.type == "Conv2D":
            kernel = shape(op.inputs[1])[:2]
            dilation = pair("dilations")
        else:
            kernel = pair("ksize")
            dilation = [1, 1]
        padding = op.get_attr("padding")
        pads = [0] * 4
        if padding == b"SAME":
            for i, axis in enumerate(spatial):
                span = (shape(tensor)[axis] - 1) * strides[i] + (kernel[i] - 1) * dilation[i] + 1
                total = max(0, span - shape(source)[axis])
                pads[i], pads[i + 2] = total // 2, total - total // 2
        elif padding == b"EXPLICIT":
            explicit = np.array(op.get_attr("explicit_paddings")).reshape(4, 2)
            pads = explicit[spatial].T.flatten().tolist()
        elif padding != b"VALID":
            raise UnsupportedOperation(f"{op.name}: unsupported padding {padding}")
        # A max window ignores -inf padding. A zero-padded window must
        # retain its Pad node because it can change a negative maximum.
        if (op.type == "MaxPool" and source.op.type == "PadV2"
                and float(self.static(source.op.inputs[2])) == -np.inf):
            before = self.static(source.op.inputs[1])
            if before[[0, fmt.index("C")]].any():
                raise UnsupportedOperation(f"{op.name}: non-spatial max padding")
            pads = (np.array(pads) + before[spatial].T.flatten()).tolist()
            source = source.op.inputs[0]
        x = self.value(source)
        dims = shape(tensor)
        if nhwc:
            x = self.transpose(x, [0, 3, 1, 2], op.name + "/nchw")
            dims = [dims[0], dims[3], dims[1], dims[2]]
        attrs = {"strides": strides, "pads": pads}
        inputs = [x]
        if op.type == "Conv2D":
            weight = self.transpose(self.value(op.inputs[1]), [3, 2, 0, 1], op.name + "/oihw")
            inputs.append(weight)
            attrs.update(dilations=dilation, groups=self.shape_of(x)[1] // self.shape_of(weight)[1])
            kind = "Conv2D"
        else:
            attrs["kernel"] = kernel
            kind = "AveragePool2D" if op.type == "AvgPool" else "MaxPool2D"
        result = self.add(kind, inputs, op.name, dims, "float32", attrs)
        return self.transpose(result, [0, 2, 3, 1], op.name + "/nhwc") if nhwc else result

    def convert(self, name, input_names):
        if len(input_names) != len(self.frozen.inputs):
            raise UnsupportedOperation("unresolved TensorFlow captures")
        for key, t in zip(input_names, self.frozen.inputs):
            if t.dtype not in (tf.float32, tf.int32, tf.int64):
                raise UnsupportedOperation(f"{key}: unsupported input dtype {t.dtype.name}")
            idx = self.add("Input", [], key, shape(t), t.dtype.name)
            self.ids[t.name] = idx
            self.inputs.append(idx)
        metadata = {"framework": "tensorflow", "tensorflow_version": tf.__version__}
        if isinstance(self.structured_outputs, dict):
            named = []

            def visit(value, path):
                if isinstance(value, dict):
                    for key in _ordered(value, "output" if not path else ""):
                        if not isinstance(key, str):
                            raise UnsupportedOperation("output dictionary keys must be strings")
                        visit(value[key], (*path, key))
                elif isinstance(value, (tuple, list)):
                    for i, child in enumerate(value):
                        visit(child, (*path, str(i)))
                else:
                    named.append(("/".join(path), value))

            visit(self.structured_outputs, ())
            if len({key for key, _ in named}) != len(named):
                raise UnsupportedOperation("output paths are ambiguous")
            for i, (key, tensor) in enumerate(named):
                metadata[f"output_{i}"] = key
                self.outputs.append(self.value(tensor))
        else:
            self.outputs = [self.value(t) for t in self.frozen.outputs]
        if not self.outputs:
            raise UnsupportedOperation("model has no tensor outputs")
        if self.entries:
            records = write_weight_package(self.weights_path, list(self.entries.values()))
            for idx, record in zip(self.entries, records):
                self.values[idx]["data"] = {"kind": "external", "package": self.weights_path.name, **record}
        return self.document(name, metadata)


def _export(function, names, graph_name, output_path, weights_path, external_threshold):
    weights = Path(weights_path) if weights_path is not None else None
    if weights and output_path and weights.resolve() == Path(output_path).resolve():
        raise ValueError("JSON and weight package must have different paths")
    if external_threshold < 0:
        raise ValueError("external_threshold must be non-negative")
    graph = Converter(function, weights, external_threshold).convert(graph_name, names)
    if output_path:
        path = Path(output_path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(graph, indent=2, allow_nan=False) + "\n")
    return graph


def export_model(model, example_inputs, graph_name="model", output_path=None,
                 weights_path=None, external_threshold=DEFAULT_EXTERNAL_THRESHOLD):
    """Trace a callable with positional tensor arguments in inference mode."""
    specs = [v if isinstance(v, tf.TensorSpec) else tf.TensorSpec.from_tensor(tf.convert_to_tensor(v))
             for v in example_inputs]
    if isinstance(model, tf.keras.Model):
        def call(*args):
            return model(args[0] if len(args) == 1 else list(args), training=False)
    else:
        call = model
    function = tf.function(call, autograph=False).get_concrete_function(*specs)
    names = [spec.name or f"input_{i}" for i, spec in enumerate(specs)]
    return _export(function, names, graph_name, output_path, weights_path, external_threshold)


def export_saved_model(path, graph_name="model", output_path=None, weights_path=None,
                       external_threshold=DEFAULT_EXTERNAL_THRESHOLD,
                       signature="serving_default", input_shapes=None):
    """Import a named SavedModel signature, binding any unknown dimensions."""
    saved = tf.saved_model.load(str(path))
    if signature not in saved.signatures:
        raise ValueError(f"signature {signature!r} not found, available: {sorted(saved.signatures)}")
    serve = saved.signatures[signature]
    _, specs = serve.structured_input_signature
    names = _ordered(specs, "input")
    overrides = input_shapes or {}
    if overrides.keys() - specs.keys():
        raise ValueError(f"unknown input shape override, expected one of {names}")
    bound = []
    for key in names:
        spec = specs[key]
        dims = tf.TensorShape(overrides.get(key, spec.shape))
        if not dims.is_fully_defined() or not spec.shape.is_compatible_with(dims):
            raise ValueError(f"{key}: supply --input-shape {key}=... compatible with {spec.shape}")
        bound.append(tf.TensorSpec(dims, spec.dtype))

    def call(*args):
        return serve(**dict(zip(names, args)))

    function = tf.function(call, autograph=False).get_concrete_function(*bound)
    return _export(function, names, graph_name, output_path, weights_path, external_threshold)
