#!/usr/bin/env python3
"""
PyTorch (torch.export / ExportedProgram) to G0-IR Converter.

Converts a decomposed ATen graph to G0-IR JSON (format v4). The graph uses
Opset 1 unless an Opset 2 operation is needed, in which case the whole graph
is written as Opset 2. Weights stay inline in the JSON by default; when a
``weights_path`` is given, tensors with at least ``external_threshold``
elements (and every non-FP32 tensor) move into a deterministic ``.girw``
package that the JSON references by file name.
"""

import json
import math
import operator
import os
import sys
import warnings
from pathlib import Path
from typing import Any, Callable, Sequence

# Prevent duplicate libomp crash on macOS
os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from g0_ir_frontend import DEFAULT_EXTERNAL_THRESHOLD, GraphBuilder as BaseGraphBuilder, write_weight_package

INT64_MAX = 2**63 - 1


class UnsupportedOperation(NotImplementedError):
    """Raised for ATen operations the exporter cannot map to G0-IR."""


class GraphBuilder(BaseGraphBuilder):
    """Accumulates G0-IR values and nodes while walking an FX graph."""

    def __init__(self, torch: Any):
        super().__init__()
        self.torch = torch
        self.constants: dict[int, Any] = {}  # value id -> torch tensor

    def dtype_str(self, dtype: Any) -> str:
        torch = self.torch
        mapping = {
            torch.float32: "float32", torch.float16: "float16",
            torch.bfloat16: "bfloat16", torch.float64: "float64",
            torch.int8: "int8", torch.uint8: "uint8", torch.int32: "int32",
            torch.int64: "int64", torch.bool: "bool",
        }
        if dtype not in mapping:
            raise UnsupportedOperation(f"unsupported dtype {dtype}")
        return mapping[dtype]

    def constant(self, name: str, tensor: Any) -> int:
        if tensor.is_floating_point():
            if not self.torch.isfinite(tensor).all().item():
                raise UnsupportedOperation(f"constant {name} contains non-finite values")
        value = self.add(
            "Constant", [], name, list(tensor.shape), self.dtype_str(tensor.dtype)
        )
        self.constants[value] = tensor.detach().cpu().contiguous()
        return value

    def scalar(self, name: str, number: Any, dtype: str) -> int:
        torch = self.torch
        target = {"float32": torch.float32, "float16": torch.float16,
                  "bfloat16": torch.bfloat16, "float64": torch.float64,
                  "int32": torch.int32, "int64": torch.int64,
                  "bool": torch.bool}.get(dtype)
        if target is None:
            raise UnsupportedOperation(f"scalar operand for dtype {dtype}")
        return self.constant(name, torch.tensor([number], dtype=target))

    def finish(
        self,
        name: str,
        weights_path: Path | None,
        external_threshold: int,
        torch_version: str,
    ) -> dict:
        torch = self.torch
        entries = []
        pending = []  # (value id, record index)
        for value_id, tensor in self.constants.items():
            dtype = self.values[value_id]["tensor"]["dtype"]
            count = tensor.numel()
            if dtype in ("int32", "int64", "bool"):
                # Integer and boolean constants (index tables, masks) are
                # always inline; .girw packages hold floating-point weights.
                values = tensor.numpy().flatten().tolist()
                if dtype == "bool":
                    storage, values = "bool", [bool(v) for v in values]
                else:
                    storage, values = "int64", [int(v) for v in values]
                self.values[value_id]["data"] = {
                    "kind": "inline", "storage_dtype": storage, "values": values,
                }
                continue
            if dtype in ("float32", "float64"):
                storage = dtype
            elif dtype in ("float16", "bfloat16"):
                storage = dtype
            else:
                raise UnsupportedOperation(
                    f"constant {self.values[value_id]['name']} has unsupported dtype {dtype}"
                )
            # float32 and float64 constants can be inline; 16-bit ones need a package.
            inline_storage = storage in ("float32", "float64")
            external = weights_path is not None and (
                not inline_storage or count >= external_threshold
            )
            if not inline_storage and not external:
                raise UnsupportedOperation(
                    f"constant {self.values[value_id]['name']} has dtype {dtype}; "
                    "pass weights_path so it can be stored in a .girw package"
                )
            if external:
                if storage == "bfloat16":
                    data = tensor.view(torch.int16).numpy().astype("<i2").tobytes()
                elif storage == "float16":
                    data = tensor.numpy().astype("<f2").tobytes()
                elif storage == "float64":
                    data = tensor.numpy().astype("<f8").tobytes()
                else:
                    data = tensor.numpy().astype("<f4").tobytes()
                entries.append((self.values[value_id]["name"], storage, count, data))
                pending.append(value_id)
            else:
                self.values[value_id]["data"] = {
                    "kind": "inline",
                    "storage_dtype": storage,
                    "values": tensor.numpy().astype(storage).flatten().tolist(),
                }
        if entries:
            records = write_weight_package(weights_path, entries)
            for value_id, record in zip(pending, records):
                self.values[value_id]["data"] = {
                    "kind": "external", "package": weights_path.name, **record,
                }
        return self.document(name, {"framework": "pytorch", "torch_version": torch_version})


def _arg(node: Any, index: int, name: str, default: Any = None) -> Any:
    if len(node.args) > index:
        return node.args[index]
    return node.kwargs.get(name, default)


def _pair(value: Any, default: int = 0) -> list[int]:
    if value is None or (isinstance(value, (list, tuple)) and len(value) == 0):
        return [default, default]
    if isinstance(value, int):
        return [value, value]
    value = [int(item) for item in value]
    return value * 2 if len(value) == 1 else value


class LazyValues(dict):
    """FX node -> G0-IR value map that creates constants on first use.

    Parameters and buffers that the graph never reads (for example
    `num_batches_tracked`) therefore never reach the output.
    """

    def __init__(self, builder: "GraphBuilder"):
        super().__init__()
        self.builder = builder
        self.pending: dict[Any, tuple[str, Any]] = {}

    def __missing__(self, node: Any) -> int:
        if node not in self.pending:
            raise KeyError(node)
        name, tensor = self.pending.pop(node)
        value = self.builder.constant(name, tensor)
        self[node] = value
        return value


class Converter:
    """Maps ATen call_function nodes onto G0-IR operations."""

    def __init__(self, ep: Any, torch: Any):
        self.ep = ep
        self.torch = torch
        self.builder = GraphBuilder(torch)
        self.values = LazyValues(self.builder)
        self.tuples: dict[Any, tuple] = {}
        aten = torch.ops.aten
        unary = {
            aten.relu.default: "ReLU", aten.sigmoid.default: "Sigmoid",
            aten.tanh.default: "Tanh", aten.neg.default: "Neg",
            aten.exp.default: "Exp", aten.sqrt.default: "Sqrt",
            aten.silu.default: "SiLU",
            aten.abs.default: "Abs", aten.sin.default: "Sin",
            aten.cos.default: "Cos",
        }
        binary = {
            aten.add.Tensor: "Add", aten.add.Scalar: "Add",
            aten.sub.Tensor: "Sub", aten.sub.Scalar: "Sub",
            aten.mul.Tensor: "Mul", aten.mul.Scalar: "Mul",
            aten.div.Tensor: "Div", aten.div.Scalar: "Div",
            aten.pow.Tensor_Tensor: "Pow",
            aten.minimum.default: "Min", aten.maximum.default: "Max",
        }
        identity = [
            aten.clone.default, aten.detach.default, aten.alias.default,
            aten.lift_fresh_copy.default, aten.dropout.default,
            aten.contiguous.default,
        ]
        self.table: dict[Any, Callable] = {}
        for target, op in unary.items():
            self.table[target] = lambda n, op=op: self.unary(n, op)
        for target, op in binary.items():
            self.table[target] = lambda n, op=op: self.binary(n, op)
        for target in identity:
            self.table[target] = self.identity
        # Newer torch.export versions record dtype checks before `.to(...)`;
        # they produce no value, and the shapes are already in the metadata.
        assert_metadata = getattr(aten, "_assert_tensor_metadata", None)
        if assert_metadata is not None:
            self.table[assert_metadata.default] = lambda n: None
        self.table.update({
            aten.addmm.default: self.addmm,
            aten.mm.default: self.matmul, aten.bmm.default: self.matmul,
            aten.matmul.default: self.matmul,
            aten.gelu.default: self.gelu,
            aten.rsqrt.default: self.rsqrt,
            aten.pow.Tensor_Scalar: self.pow_scalar,
            aten.mean.dim: lambda n: self.reduce(n, "ReduceMean"),
            aten.sum.dim_IntList: lambda n: self.reduce(n, "ReduceSum"),
            aten.amax.default: lambda n: self.reduce(n, "ReduceMax"),
            aten.amin.default: lambda n: self.reduce(n, "ReduceMin"),
            aten.argmax.default: self.argmax,
            aten.clamp.default: self.clamp,
            aten.clamp_min.default: lambda n: self.clamp(n, upper=False),
            aten.clamp_max.default: lambda n: self.clamp(n, lower=False),
            aten.any.dim: self.any, aten.any.dims: self.any,
            aten.any.default: self.any,
            aten._softmax.default: self.softmax, aten.softmax.int: self.softmax,
            aten.permute.default: self.transpose, aten.t.default: self.transpose,
            aten.transpose.int: self.transpose,
            aten.view.default: self.reshape, aten.reshape.default: self.reshape,
            aten._unsafe_view.default: self.reshape,
            aten.flatten.using_ints: self.reshape,
            aten.cat.default: self.concat,
            aten.slice.Tensor: self.slice, aten.select.int: self.select,
            aten.unsqueeze.default: self.unsqueeze,
            aten.squeeze.dim: self.squeeze, aten.squeeze.dims: self.squeeze,
            aten.squeeze.default: self.squeeze,
            aten.expand.default: self.expand,
            aten.constant_pad_nd.default: self.pad,
            aten.convolution.default: self.convolution,
            aten.conv2d.default: self.convolution,
            aten.max_pool2d.default: self.max_pool,
            aten.max_pool2d_with_indices.default: self.max_pool,
            aten.avg_pool2d.default: self.avg_pool,
            aten.adaptive_avg_pool2d.default: self.adaptive_avg_pool,
            aten._native_batch_norm_legit_no_training.default: self.batch_norm,
            aten.native_layer_norm.default: self.layer_norm,
            operator.getitem: self.getitem,
            aten.embedding.default: self.embedding,
            aten.eq.Tensor: lambda n: self.compare(n, "Equal"),
            aten.eq.Scalar: lambda n: self.compare(n, "Equal"),
            aten.lt.Tensor: lambda n: self.compare(n, "Less"),
            aten.lt.Scalar: lambda n: self.compare(n, "Less"),
            aten.le.Tensor: lambda n: self.compare(n, "LessOrEqual"),
            aten.le.Scalar: lambda n: self.compare(n, "LessOrEqual"),
            aten.gt.Tensor: lambda n: self.compare(n, "Greater"),
            aten.gt.Scalar: lambda n: self.compare(n, "Greater"),
            aten.ge.Tensor: lambda n: self.compare(n, "GreaterOrEqual"),
            aten.ge.Scalar: lambda n: self.compare(n, "GreaterOrEqual"),
            aten.logical_and.default: lambda n: self.logical(n, "And"),
            aten.logical_or.default: lambda n: self.logical(n, "Or"),
            aten.bitwise_and.Tensor: lambda n: self.logical(n, "And"),
            aten.bitwise_or.Tensor: lambda n: self.logical(n, "Or"),
            aten.logical_not.default: self.logical_not,
            aten.bitwise_not.default: self.logical_not,
            aten._to_copy.default: self.cast,
            aten.to.dtype: self.cast,
            aten.arange.start_step: self.arange,
            aten.arange.start: self.arange,
            aten.arange.default: self.arange,
            aten.full.default: self.full,
            aten.full_like.default: self.full,
            aten.scalar_tensor.default: self.full,
            aten.where.self: self.where,
            aten.erf.default: lambda n: self.unary(n, "Erf"),
            aten.log.default: lambda n: self.unary(n, "Log"),
            aten._log_softmax.default: self.log_softmax,
            aten.split_with_sizes.default: self.split,
        })

    # -- helpers -----------------------------------------------------------

    def meta(self, node: Any) -> tuple[list[int], str]:
        val = node.meta.get("val")
        if val is None:
            raise UnsupportedOperation(f"node {node.name} has no shape metadata")
        if isinstance(val, (tuple, list)):
            val = val[0]
        return [int(dim) for dim in val.shape], self.builder.dtype_str(val.dtype)

    def operand(self, node: Any, arg: Any, dtype: str) -> int:
        if isinstance(arg, self.torch.fx.Node):
            return self.values[arg]
        if isinstance(arg, (int, float, bool)):
            number = float(arg) if dtype.startswith(("float", "bfloat")) else arg
            if node in getattr(self, "mask_constants", ()) and number == float("-inf"):
                number = self.torch.finfo(self.torch.float32).min
            return self.builder.scalar(f"{node.name}_scalar", number, dtype)
        raise UnsupportedOperation(f"unsupported operand {arg!r} at {node.name}")

    def emit(self, node: Any, operation: str, inputs: list[int], attributes=None,
             metadata=None) -> int:
        shape, dtype = self.meta(node)
        value = self.builder.add(operation, inputs, node.name, shape, dtype,
                                 attributes, metadata)
        self.values[node] = value
        return value

    # -- operation handlers ------------------------------------------------

    def identity(self, node: Any) -> None:
        self.values[node] = self.values[node.args[0]]

    def unary(self, node: Any, operation: str) -> None:
        self.emit(node, operation, [self.values[node.args[0]]])

    def binary(self, node: Any, operation: str) -> None:
        if _arg(node, 2, "alpha", 1) != 1:
            raise UnsupportedOperation(f"{node.name}: alpha != 1 is not supported")
        _, dtype = self.meta(node)
        left = self.operand(node, node.args[0], dtype)
        right = self.operand(node, node.args[1], dtype)
        self.emit(node, operation, [left, right])

    def addmm(self, node: Any) -> None:
        if _arg(node, 3, "beta", 1) != 1 or _arg(node, 4, "alpha", 1) != 1:
            raise UnsupportedOperation(f"{node.name}: beta/alpha != 1 is not supported")
        bias, source, weight = (self.values[arg] for arg in node.args[:3])
        shape, dtype = self.meta(node)
        product = self.builder.add("MatMul", [source, weight], f"{node.name}_mm", shape, dtype)
        self.emit(node, "Add", [product, bias])

    def matmul(self, node: Any) -> None:
        self.emit(node, "MatMul", [self.values[node.args[0]], self.values[node.args[1]]])

    def gelu(self, node: Any) -> None:
        approximate = "tanh" if _arg(node, 1, "approximate", "none") == "tanh" else "none"
        self.emit(node, "GELU", [self.values[node.args[0]]], {"approximate": approximate})

    def operand_dtype(self, node: Any) -> str:
        """The dtype of the first tensor operand, used to type scalars."""
        for arg in node.args:
            if isinstance(arg, self.torch.fx.Node):
                return self.builder.dtype_of(self.values[arg])
        raise UnsupportedOperation(f"{node.name}: no tensor operand")

    def compare(self, node: Any, operation: str) -> None:
        dtype = self.operand_dtype(node)
        left = self.operand(node, node.args[0], dtype)
        right = self.operand(node, node.args[1], dtype)
        self.emit(node, operation, [left, right])

    def logical(self, node: Any, operation: str) -> None:
        inputs = [self.values[arg] for arg in node.args[:2]]
        for value in inputs:
            if self.builder.dtype_of(value) != "bool":
                raise UnsupportedOperation(
                    f"{node.name}: bitwise operations are only supported on bool tensors"
                )
        self.emit(node, operation, inputs)

    def logical_not(self, node: Any) -> None:
        source = self.values[node.args[0]]
        if self.builder.dtype_of(source) != "bool":
            raise UnsupportedOperation(f"{node.name}: bitwise_not is only supported on bool")
        self.emit(node, "Not", [source])

    def cast(self, node: Any) -> None:
        source = self.values[node.args[0]]
        _, dtype = self.meta(node)
        if self.builder.dtype_of(source) == dtype:
            self.values[node] = source
        else:
            self.emit(node, "Cast", [source], {"to": dtype})

    def arange(self, node: Any) -> None:
        aten = self.torch.ops.aten
        if node.target == aten.arange.default:
            start, end, step = 0, node.args[0], 1
        else:
            start = node.args[0]
            end = node.args[1]
            step = _arg(node, 2, "step", 1)
        _, dtype = self.meta(node)
        integer = dtype in ("int32", "int64")
        convert = int if integer else float
        self.emit(node, "Range", [], {
            "start": convert(start), "limit": convert(end), "delta": convert(step),
        })

    def full(self, node: Any) -> None:
        shape, dtype = self.meta(node)
        value = node.args[1] if node.target != self.torch.ops.aten.scalar_tensor.default \
            else node.args[0]
        torch_dtype = node.meta["val"].dtype
        if node in getattr(self, "mask_constants", ()):
            value = self.torch.finfo(torch_dtype).min
        self.values[node] = self.builder.constant(
            node.name, self.torch.full(shape, value, dtype=torch_dtype)
        )

    def where(self, node: Any) -> None:
        _, dtype = self.meta(node)
        condition = self.values[node.args[0]]
        on_true = self.operand(node, node.args[1], dtype)
        on_false = self.operand(node, node.args[2], dtype)
        self.emit(node, "Where", [condition, on_true, on_false])

    def embedding(self, node: Any) -> None:
        weight, indices = node.args[:2]
        self.emit(node, "Gather", [self.values[weight], self.values[indices]], {"axis": 0})

    def log_softmax(self, node: Any) -> None:
        # x - max - log(sum(exp(x - max))) avoids log(0) for tiny probabilities.
        source = self.values[node.args[0]]
        shape, dtype = self.meta(node)
        dim = int(_arg(node, 1, "dim", -1)) % len(shape)
        reduced = list(shape)
        reduced[dim] = 1
        add = self.builder.add
        maximum = add("ReduceMax", [source], f"{node.name}_max", reduced, dtype,
                      {"axes": [dim], "keepdims": True})
        shifted = add("Sub", [source, maximum], f"{node.name}_shifted", shape, dtype)
        exponent = add("Exp", [shifted], f"{node.name}_exp", shape, dtype)
        total = add("ReduceSum", [exponent], f"{node.name}_sum", reduced, dtype,
                    {"axes": [dim], "keepdims": True})
        log_total = add("Log", [total], f"{node.name}_log", reduced, dtype)
        self.emit(node, "Sub", [shifted, log_total])

    def split(self, node: Any) -> None:
        source = node.args[0]
        sizes = [int(size) for size in node.args[1]]
        dim = int(_arg(node, 2, "dim", 0))
        shape = list(source.meta["val"].shape)
        dim %= len(shape)
        _, dtype = self.meta(node)
        pieces, offset = [], 0
        for index, size in enumerate(sizes):
            piece_shape = list(shape)
            piece_shape[dim] = size
            pieces.append(self.builder.add(
                "Slice", [self.values[source]], f"{node.name}_{index}", piece_shape, dtype,
                {"starts": [offset], "ends": [offset + size], "axes": [dim], "steps": [1]},
            ))
            offset += size
        self.tuples[node] = tuple(pieces)

    def rsqrt(self, node: Any) -> None:
        shape, dtype = self.meta(node)
        source = self.values[node.args[0]]
        root = self.builder.add("Sqrt", [source], f"{node.name}_sqrt", shape, dtype)
        one = self.builder.scalar(f"{node.name}_one", 1.0, dtype)
        self.emit(node, "Div", [one, root])

    def pow_scalar(self, node: Any) -> None:
        exponent = node.args[1]
        source = self.values[node.args[0]]
        if exponent == 2:
            self.emit(node, "Mul", [source, source])
        elif exponent == 0.5:
            self.emit(node, "Sqrt", [source])
        else:
            _, dtype = self.meta(node)
            exponent = self.operand(node, exponent, dtype)
            self.emit(node, "Pow", [source, exponent])

    def clamp(self, node: Any, lower: bool = True, upper: bool = True) -> None:
        """`clamp`, `clamp_min`, `clamp_max` with scalar bounds as `Clip`."""
        _, dtype = self.meta(node)
        if not dtype.startswith(("float", "bfloat")):
            raise UnsupportedOperation(f"{node.name}: clamp is only supported on floats")
        attributes = {}
        if lower and upper:
            bounds = {"min": _arg(node, 1, "min"), "max": _arg(node, 2, "max")}
        elif lower:
            bounds = {"min": _arg(node, 1, "min")}
        else:
            bounds = {"max": _arg(node, 1, "max")}
        for key, bound in bounds.items():
            if bound is None:
                continue
            if not isinstance(bound, (int, float)):
                raise UnsupportedOperation(f"{node.name}: clamp bounds must be numbers")
            attributes[key] = float(bound)
        self.emit(node, "Clip", [self.values[node.args[0]]], attributes)

    def argmax(self, node: Any) -> None:
        dim = _arg(node, 1, "dim")
        if dim is None:
            raise UnsupportedOperation(f"{node.name}: argmax without dim is not supported")
        keepdim = bool(_arg(node, 2, "keepdim", False))
        self.emit(node, "ArgMax", [self.values[node.args[0]]],
                  {"axis": int(dim), "keepdims": keepdim})

    def reduce(self, node: Any, operation: str) -> None:
        source = node.args[0]
        rank = len(source.meta["val"].shape)
        dims = _arg(node, 1, "dim", [])
        dims = list(range(rank)) if not dims else [int(d) for d in dims]
        keepdim = bool(_arg(node, 2, "keepdim", False))
        self.emit(node, operation, [self.values[source]],
                  {"axes": dims, "keepdims": keepdim})

    def any(self, node: Any) -> None:
        """`any` as Cast(bool -> float32), ReduceMax, Cast(-> bool)."""
        source = node.args[0]
        shape = [int(dim) for dim in source.meta["val"].shape]
        dims = _arg(node, 1, "dim", None)
        if dims is None:
            dims = list(range(len(shape)))
        elif isinstance(dims, int):
            dims = [dims]
        dims = [int(d) for d in dims]
        keepdim = bool(_arg(node, 2, "keepdim", False))
        out_shape, _ = self.meta(node)
        as_float = self.builder.add(
            "Cast", [self.values[source]], f"{node.name}_float", shape, "float32",
            {"to": "float32"},
        )
        maximum = self.builder.add(
            "ReduceMax", [as_float], f"{node.name}_max", out_shape, "float32",
            {"axes": dims, "keepdims": keepdim},
        )
        self.emit(node, "Cast", [maximum], {"to": "bool"})

    def softmax(self, node: Any) -> None:
        self.emit(node, "Softmax", [self.values[node.args[0]]],
                  {"axis": int(_arg(node, 1, "dim", -1))})

    def transpose(self, node: Any) -> None:
        source = node.args[0]
        rank = len(source.meta["val"].shape)
        target = node.target
        aten = self.torch.ops.aten
        if target == aten.t.default:
            perm = [1, 0] if rank == 2 else list(range(rank))
        elif target == aten.permute.default:
            perm = [int(p) % rank for p in node.args[1]]
        else:
            first, second = int(node.args[1]) % rank, int(node.args[2]) % rank
            perm = list(range(rank))
            perm[first], perm[second] = perm[second], perm[first]
        if perm == list(range(rank)):
            self.values[node] = self.values[source]
        else:
            self.emit(node, "Transpose", [self.values[source]], {"perm": perm})

    def reshape(self, node: Any) -> None:
        shape, _ = self.meta(node)
        self.emit(node, "Reshape", [self.values[node.args[0]]], {"shape": shape})

    def concat(self, node: Any) -> None:
        inputs = [self.values[arg] for arg in node.args[0]]
        self.emit(node, "Concat", inputs, {"axis": int(_arg(node, 1, "dim", 0))})

    def slice(self, node: Any) -> None:
        dim = int(_arg(node, 1, "dim", 0))
        start = _arg(node, 2, "start", None)
        end = _arg(node, 3, "end", None)
        step = int(_arg(node, 4, "step", 1))
        self.emit(node, "Slice", [self.values[node.args[0]]], {
            "starts": [0 if start is None else int(start)],
            "ends": [INT64_MAX if end is None else min(int(end), INT64_MAX)],
            "axes": [dim],
            "steps": [step],
        })

    def select(self, node: Any) -> None:
        source = node.args[0]
        shape = list(source.meta["val"].shape)
        dim = int(node.args[1]) % len(shape)
        index = int(node.args[2])
        index = index + shape[dim] if index < 0 else index
        sliced_shape = list(shape)
        sliced_shape[dim] = 1
        sliced = self.builder.add(
            "Slice", [self.values[source]], f"{node.name}_slice", sliced_shape,
            self.meta(node)[1],
            {"starts": [index], "ends": [index + 1], "axes": [dim], "steps": [1]},
        )
        self.emit(node, "Squeeze", [sliced], {"axes": [dim]})

    def unsqueeze(self, node: Any) -> None:
        shape, _ = self.meta(node)
        dim = int(node.args[1])
        self.emit(node, "Unsqueeze", [self.values[node.args[0]]],
                  {"axes": [dim % len(shape)]})

    def squeeze(self, node: Any) -> None:
        source = node.args[0]
        in_shape = list(source.meta["val"].shape)
        wanted = _arg(node, 1, "dim", None)
        if wanted is None:
            dims = range(len(in_shape))
        elif isinstance(wanted, int):
            dims = [wanted]
        else:
            dims = wanted
        axes = sorted({int(d) % len(in_shape) for d in dims if in_shape[int(d) % len(in_shape)] == 1})
        if not axes:
            self.values[node] = self.values[source]
        else:
            self.emit(node, "Squeeze", [self.values[source]], {"axes": axes})

    def expand(self, node: Any) -> None:
        shape, _ = self.meta(node)
        source = node.args[0]
        if list(source.meta["val"].shape) == list(shape):
            # torch.export lowers matmul to expands that keep the shape.
            self.values[node] = self.values[source]
            return
        self.emit(node, "Expand", [self.values[source]], {"shape": shape})

    def pad(self, node: Any) -> None:
        source = node.args[0]
        rank = len(source.meta["val"].shape)
        amounts = [int(p) for p in node.args[1]]
        if any(p < 0 for p in amounts):
            raise UnsupportedOperation(f"{node.name}: negative padding is not supported")
        before, after = [0] * rank, [0] * rank
        for index in range(len(amounts) // 2):
            axis = rank - 1 - index
            before[axis], after[axis] = amounts[2 * index], amounts[2 * index + 1]
        self.emit(node, "Pad", [self.values[source]], {
            "pads": before + after,
            "mode": "constant",
            "value": float(_arg(node, 2, "value", 0.0) or 0.0),
        })

    def convolution(self, node: Any) -> None:
        aten = self.torch.ops.aten
        if node.target == aten.conv2d.default:
            source, weight, bias = node.args[:3]
            stride = _arg(node, 3, "stride", [1, 1])
            padding = _arg(node, 4, "padding", [0, 0])
            dilation = _arg(node, 5, "dilation", [1, 1])
            groups = _arg(node, 6, "groups", 1)
            transposed = False
        else:
            source, weight, bias = node.args[:3]
            stride, padding, dilation = node.args[3:6]
            transposed = node.args[6]
            groups = node.args[8]
        if transposed or len(weight.meta["val"].shape) != 4:
            raise UnsupportedOperation(f"{node.name}: only 2D non-transposed convolution")
        ph, pw = _pair(padding)
        inputs = [self.values[source], self.values[weight]]
        if bias is not None:
            inputs.append(self.values[bias])
        self.emit(node, "Conv2D", inputs, {
            "strides": _pair(stride, 1),
            "pads": [ph, pw, ph, pw],
            "dilations": _pair(dilation, 1),
            "groups": int(groups),
        })

    def max_pool(self, node: Any) -> None:
        kernel = _pair(node.args[1])
        stride = _pair(_arg(node, 2, "stride", []), 0) if _arg(node, 2, "stride", []) else kernel
        padding = _pair(_arg(node, 3, "padding", 0))
        if _pair(_arg(node, 4, "dilation", 1), 1) != [1, 1] or _arg(node, 5, "ceil_mode", False):
            raise UnsupportedOperation(f"{node.name}: dilation/ceil_mode not supported")
        value = self.emit(node, "MaxPool2D", [self.values[node.args[0]]], {
            "kernel": kernel, "strides": stride,
            "pads": [padding[0], padding[1], padding[0], padding[1]],
        })
        if node.target == self.torch.ops.aten.max_pool2d_with_indices.default:
            self.tuples[node] = (value,)

    def avg_pool(self, node: Any) -> None:
        kernel = _pair(node.args[1])
        stride = _pair(_arg(node, 2, "stride", []), 0) if _arg(node, 2, "stride", []) else kernel
        padding = _pair(_arg(node, 3, "padding", 0))
        if _arg(node, 4, "ceil_mode", False) or _arg(node, 6, "divisor_override", None):
            raise UnsupportedOperation(f"{node.name}: ceil_mode/divisor_override not supported")
        self.emit(node, "AveragePool2D", [self.values[node.args[0]]], {
            "kernel": kernel, "strides": stride,
            "pads": [padding[0], padding[1], padding[0], padding[1]],
            "count_include_pad": bool(_arg(node, 5, "count_include_pad", True)),
        })

    def adaptive_avg_pool(self, node: Any) -> None:
        size = _pair(node.args[1])
        shape = node.args[0].meta["val"].shape
        if size != [1, 1]:
            raise UnsupportedOperation(f"{node.name}: only adaptive pooling to 1x1")
        kernel = [int(shape[2]), int(shape[3])]
        self.emit(node, "AveragePool2D", [self.values[node.args[0]]], {
            "kernel": kernel, "strides": kernel, "pads": [0, 0, 0, 0],
            "count_include_pad": False,
        })

    def parameter(self, node: Any, arg: Any, channels: int, fill: float, dtype: str) -> int:
        if arg is not None:
            return self.values[arg]
        tensor = self.torch.full((channels,), fill, dtype=getattr(self.torch, dtype))
        return self.builder.constant(f"{node.name}_default", tensor)

    def batch_norm(self, node: Any) -> None:
        source, weight, bias, mean, variance = node.args[:5]
        shape = list(source.meta["val"].shape)
        if len(shape) != 4:
            raise UnsupportedOperation(f"{node.name}: only 4D batch norm")
        _, dtype = self.meta(node)
        channels = shape[1]
        inputs = [
            self.values[source],
            self.parameter(node, weight, channels, 1.0, dtype),
            self.parameter(node, bias, channels, 0.0, dtype),
            self.values[mean],
            self.values[variance],
        ]
        value = self.emit(node, "BatchNorm2D", inputs,
                          {"epsilon": float(_arg(node, 6, "eps", 1e-5))})
        self.tuples[node] = (value,)

    def layer_norm(self, node: Any) -> None:
        source, normalized, weight, bias = node.args[:4]
        normalized = [int(dim) for dim in normalized]
        _, dtype = self.meta(node)
        inputs = [self.values[source]]
        if weight is not None or bias is not None:
            if weight is not None:
                inputs.append(self.values[weight])
            else:
                ones = self.torch.ones(normalized, dtype=getattr(self.torch, dtype))
                inputs.append(self.builder.constant(f"{node.name}_scale", ones))
            if bias is not None:
                inputs.append(self.values[bias])
        value = self.emit(node, "LayerNorm", inputs, {
            "normalized_shape": normalized,
            "epsilon": float(_arg(node, 4, "eps", 1e-5)),
        })
        self.tuples[node] = (value,)

    def getitem(self, node: Any) -> None:
        source, index = node.args
        if source not in self.tuples or index >= len(self.tuples[source]):
            raise UnsupportedOperation(
                f"{node.name}: tuple result {index} of {source.name} is not supported"
            )
        self.values[node] = self.tuples[source][index]

    # -- graph walk --------------------------------------------------------

    def placeholder(self, node: Any) -> None:
        ep, builder = self.ep, self.builder
        signature = ep.graph_signature
        shape, dtype = self.meta(node)
        if node.name in signature.inputs_to_parameters:
            tensor = ep.state_dict[signature.inputs_to_parameters[node.name]]
            self.values.pending[node] = (node.name, tensor)
        elif node.name in signature.inputs_to_buffers:
            key = signature.inputs_to_buffers[node.name]
            tensor = ep.state_dict[key] if key in ep.state_dict else ep.constants[key]
            self.values.pending[node] = (node.name, tensor)
        elif node.name in signature.inputs_to_lifted_tensor_constants:
            tensor = ep.constants[signature.inputs_to_lifted_tensor_constants[node.name]]
            self.values.pending[node] = (node.name, tensor)
        else:
            value = builder.add("Input", [], node.name, shape, dtype)
            builder.inputs.append(value)
            self.values[node] = value

    def attention_mask_constants(self):
        """Recognize decomposed FP32 attention with an explicit all-masked-row guard.

        The finite sentinel preserves the softmax result for ordinary finite
        attention scores. Keep rejection of unrelated non-finite constants.
        """
        aten = self.torch.ops.aten
        replacements = set()

        def guarded_scores(scores):
            users = list(scores.users)
            softmax = next((u for u in users if u.target == aten._softmax.default), None)
            equal = next((u for u in users if u.target == aten.eq.Scalar), None)
            if len(users) != 2 or softmax is None or equal is None or equal.args != (scores, float("-inf")):
                return None
            chain = equal
            for target in (aten.logical_not.default, aten.any.dim, aten.logical_not.default, aten.where.self):
                if len(chain.users) != 1:
                    return None
                successor = next(iter(chain.users))
                if successor.target != target or successor.args[0] != chain:
                    return None
                if target == aten.any.dim and successor.args[1:] != (softmax.args[1], True):
                    return None
                chain = successor
            zero = chain.args[1]
            if (chain.args[2] != softmax or zero.target != aten.full_like.default
                    or zero.args != (softmax, 0) or set(softmax.users) != {zero, chain}):
                return None
            return equal

        def mask_uses(node):
            if not node.users:
                return None
            matches = set()
            for user in node.users:
                if user.target in (aten.view.default, aten.expand.default, aten.clone.default) and user.args[0] == node:
                    found = mask_uses(user)
                elif user.target == aten.add.Tensor:
                    equal = guarded_scores(user)
                    found = {equal} if equal is not None else None
                else:
                    found = None
                if found is None:
                    return None
                matches.update(found)
            return matches

        for node in self.ep.graph.nodes:
            if node.target != aten.scalar_tensor.default or node.args != (float("-inf"),):
                continue
            if node.meta["val"].dtype != self.torch.float32 or len(node.users) != 1:
                continue
            mask = next(iter(node.users))
            if mask.target != aten.where.self or mask.args[1] != node:
                continue
            zero = mask.args[2]
            if zero.target != aten.full_like.default or zero.args != (mask.args[0], 0):
                continue
            matches = mask_uses(mask)
            if matches:
                replacements.update(matches)
                replacements.add(node)
        return replacements

    def convert(self) -> GraphBuilder:
        self.mask_constants = self.attention_mask_constants()
        for node in self.ep.graph.nodes:
            if node.op == "placeholder":
                self.placeholder(node)
            elif node.op == "call_function":
                handler = self.table.get(node.target)
                if handler is None:
                    raise UnsupportedOperation(f"Unsupported ATen op: {node.target}")
                handler(node)
            elif node.op == "output":
                outputs = node.args[0]
                outputs = outputs if isinstance(outputs, (tuple, list)) else [outputs]
                self.builder.outputs.extend(self.values[o] for o in outputs)
        return self.builder


def export_torch_to_g0_ir(
    ep: Any,
    graph_name: str = "torch_model",
    weights_path: Path | str | None = None,
    external_threshold: int = DEFAULT_EXTERNAL_THRESHOLD,
) -> dict:
    """Converts a `torch.export.ExportedProgram` to a G0-IR format v4 dict.

    With `weights_path`, large and non-FP32 tensors are written to a `.girw`
    package there and referenced by its file name; otherwise FP32 data stays
    inline in the returned document.
    """
    import torch

    builder = Converter(ep, torch).convert()
    return builder.finish(
        graph_name,
        Path(weights_path) if weights_path is not None else None,
        external_threshold,
        torch.__version__,
    )


# Sample sizes for the three exports `export_model` compares to find symbolic
# dimensions: distinct primes per dimension, so how a number changes between
# the exports identifies the dimension expression behind it. Size 1 is
# avoided because torch.export specializes broadcasting on it.
DEFAULT_DIMENSION_SIZES = [
    (5, 7, 11), (13, 17, 19), (23, 29, 31), (37, 41, 43), (47, 53, 59),
]


class DimensionError(ValueError):
    """Raised when a model's graph depends on a dynamic dimension in a way a
    G0-IR template cannot express: a number that is not `c * (product of
    dimensions) + d`, a scalar attribute, a changing node structure, or
    changing weights."""


def resize_axis(torch: Any, tensor: Any, axis: int, size: int) -> Any:
    """Returns `tensor` with `axis` resized to `size` by repeating its slices,
    so index and token tensors keep valid values."""
    index = torch.arange(size) % tensor.shape[axis]
    return tensor.index_select(axis, index)


def _sized_inputs(torch: Any, example_inputs: Sequence[Any], dynamic_dims: dict, sizes: dict) -> tuple:
    inputs = list(example_inputs)
    for name, places in dynamic_dims.items():
        for input_index, axis in places:
            if not 0 <= input_index < len(inputs):
                raise DimensionError(f"dimension `{name}`: no example input {input_index}")
            tensor = inputs[input_index]
            if not -tensor.dim() <= axis < tensor.dim():
                raise DimensionError(
                    f"dimension `{name}`: input {input_index} has no axis {axis}"
                )
            inputs[input_index] = resize_axis(torch, tensor, axis % tensor.dim(), sizes[name])
    return tuple(inputs)


def _symbol_position(path: tuple, first: dict) -> bool:
    """Whether a template may name a dimension at `path`: a tensor shape, an
    integer-array attribute, or the values of an inline int64 constant."""
    if len(path) == 5 and path[0] == "values" and path[2:4] == ("tensor", "shape"):
        return True
    if len(path) == 5 and path[0] == "nodes" and path[2] == "attributes":
        return True
    if len(path) == 5 and path[0] == "values" and path[2:4] == ("data", "values"):
        data = first["values"][path[1]]["data"]
        return data.get("kind") == "inline" and data.get("storage_dtype") == "int64"
    return False


def _fit_expression(samples: Sequence[int], sizes: dict[str, tuple]) -> str | None:
    """Finds `c * (product of some dimensions) + d` with integer `c != 0` and
    `d` that yields `samples[k]` under the k-th sample sizes, preferring fewer
    dimensions, and returns it in template syntax (`B*5`, `N+1`, `B*T`)."""
    from itertools import combinations

    names = list(sizes)
    for count in range(1, len(names) + 1):
        for subset in combinations(names, count):
            products = [math.prod(sizes[name][k] for name in subset) for k in range(len(samples))]
            if products[1] == products[0]:
                continue
            scale, remainder = divmod(samples[1] - samples[0], products[1] - products[0])
            if remainder or scale == 0:
                continue
            offset = samples[0] - scale * products[0]
            if all(scale * p + offset == v for p, v in zip(products, samples)):
                text = "*".join(subset)
                if scale == -1:
                    text = None  # a leading minus is not template syntax
                elif scale != 1:
                    text = f"{text}*{scale}" if scale > 0 else None
                if text is None:
                    continue
                if offset > 0:
                    text += f"+{offset}"
                elif offset < 0:
                    text += f"-{-offset}"
                return text
    return None


def merge_dimension_exports(exports: Sequence[dict], sizes: dict[str, tuple]) -> dict:
    """Builds a G0-IR template from exports of one model that differ only in
    the sizes of the dynamic dimensions (`sizes[name][k]` in `exports[k]`).

    Every number that changes between the exports must follow one expression
    `c * (product of dimensions) + d` and sit where a template may name a
    dimension; it is replaced by that expression. Anything else that differs
    raises `DimensionError`.
    """
    first = exports[0]

    def where(path: tuple) -> str:
        return "/".join(str(part) for part in path)

    def merge(items: list, path: tuple) -> Any:
        head = items[0]
        if all(isinstance(item, dict) for item in items):
            if any(item.keys() != head.keys() for item in items):
                raise DimensionError(f"the graph structure at {where(path)} depends on a dynamic dimension")
            return {key: merge([item[key] for item in items], path + (key,)) for key in head}
        if all(isinstance(item, list) for item in items):
            if any(len(item) != len(head) for item in items):
                raise DimensionError(f"the length of {where(path)} depends on a dynamic dimension")
            return [merge(list(column), path + (index,)) for index, column in enumerate(zip(*items))]
        if all(item == head and type(item) is type(head) for item in items):
            return head
        integral = all(isinstance(item, int) and not isinstance(item, bool) for item in items)
        expression = _fit_expression(items, sizes) if integral else None
        if expression is None:
            raise DimensionError(
                f"{where(path)} changes as {items!r} with the sample sizes; it is not a "
                "dimension expression c*(product of dimensions)+d"
            )
        if not _symbol_position(path, first):
            raise DimensionError(
                f"{where(path)} depends on `{expression}`, but a template can name "
                "dimensions only in tensor shapes, integer-array attributes and int64 constants"
            )
        return expression

    merged = merge(list(exports), ())
    template = {}
    for key, value in merged.items():
        template[key] = value
        if key == "name":
            template["dimensions"] = list(sizes)
    return template


def export_model(
    model: Any,
    example_inputs: Sequence[Any],
    graph_name: str = "model",
    output_path: Path | str | None = None,
    weights_path: Path | str | None = None,
    external_threshold: int = DEFAULT_EXTERNAL_THRESHOLD,
    dynamic_dims: dict[str, Sequence[tuple[int, int]]] | None = None,
    dimension_sizes: dict[str, tuple[int, int]] | None = None,
) -> dict:
    """Exports a PyTorch nn.Module to a G0-IR dict and optionally writes JSON.

    When `weights_path` is set, the `.girw` package is written next to the
    JSON (the JSON references it by file name, so keep both in one directory
    or pass that directory to `g0-ir ... --weights`).

    `dynamic_dims` makes the result a template with symbolic dimensions:
    `{"N": [(0, 0)]}` names axis 0 of example input 0 `N` (one dimension may
    cover several inputs). The model is exported three times, with the axes
    resized to three sample sizes per dimension (`dimension_sizes`, default
    `DEFAULT_DIMENSION_SIZES`), and the graphs are merged by
    `merge_dimension_exports`; sizes that follow from a dimension, such as
    `B*5` after flattening, become expressions. Bind the dimensions later with
    `g0-ir <command> model.json --dim N=8`.
    """
    from torch.export import export

    model.eval()
    if dynamic_dims:
        import tempfile
        import torch

        names = list(dynamic_dims)
        if len(names) > len(DEFAULT_DIMENSION_SIZES) and not dimension_sizes:
            raise DimensionError(f"pass dimension_sizes for more than {len(DEFAULT_DIMENSION_SIZES)} dimensions")
        sizes = dict(dimension_sizes or {})
        for index, name in enumerate(names):
            sizes.setdefault(name, DEFAULT_DIMENSION_SIZES[index])
        sizes = {name: tuple(sizes[name]) for name in names}
        if any(len(pair) != 3 for pair in sizes.values()):
            raise DimensionError("dimension_sizes needs three sample sizes per dimension")
        exports = []
        with tempfile.TemporaryDirectory() as scratch:
            for pass_index in range(3):
                inputs = _sized_inputs(
                    torch, example_inputs, dynamic_dims,
                    {name: samples[pass_index] for name, samples in sizes.items()},
                )
                ep = export(model, inputs).run_decompositions()
                package = None
                if weights_path is not None:
                    package = Path(weights_path) if pass_index == 0 else Path(scratch) / Path(weights_path).name
                exports.append(export_torch_to_g0_ir(
                    ep, graph_name=graph_name, weights_path=package,
                    external_threshold=external_threshold,
                ))
                if package is not None and pass_index > 0 and package.exists():
                    if package.read_bytes() != Path(weights_path).read_bytes():
                        raise DimensionError("the weights depend on a dynamic dimension")
        ir_dict = merge_dimension_exports(exports, sizes)
    else:
        ep = export(model, tuple(example_inputs)).run_decompositions()
        ir_dict = export_torch_to_g0_ir(
            ep, graph_name=graph_name, weights_path=weights_path,
            external_threshold=external_threshold,
        )

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with open(out, "w") as f:
            json.dump(ir_dict, f, indent=2)

    return ir_dict
