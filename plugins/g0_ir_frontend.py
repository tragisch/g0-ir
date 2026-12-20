"""Shared JSON v4 graph construction and .girw serialization for Python frontends."""

import struct
from pathlib import Path
from typing import Sequence

FORMAT_VERSION = 4
DEFAULT_EXTERNAL_THRESHOLD = 4096

OPSET2_OPERATIONS = {
    "Sub", "Mul", "Div", "Neg", "Exp", "Sqrt", "GELU", "SiLU", "ReduceMean",
    "ReduceSum", "ReduceMax", "Concat", "Gather", "Slice", "Expand", "Squeeze",
    "Unsqueeze", "Pad", "Where", "Conv2D", "MaxPool2D", "AveragePool2D",
    "BatchNorm2D", "LayerNorm", "RMSNorm",
}

OPSET3_OPERATIONS = {
    "Equal", "Less", "LessOrEqual", "Greater", "GreaterOrEqual", "And", "Or",
    "Not", "Cast", "Range", "Erf", "Log",
}

OPSET5_OPERATIONS = {
    "Abs", "Sin", "Cos", "Pow", "Min", "Max", "Clip", "ReduceMin", "ArgMax",
}

# G0-IR weight-package storage codes (see src/weights.rs).
STORAGE_CODES = {"float16": 1, "bfloat16": 2, "float32": 3, "float64": 8}
PACKAGE_MAGIC = b"GIRWPKG\0"
PACKAGE_VERSION = 1
PACKAGE_HEADER_SIZE = 24


def write_weight_package(path: Path, entries: Sequence[tuple[str, str, int, bytes]]) -> list[dict]:
    """Writes a `.girw` package and returns each entry's external data record.

    `entries` holds `(name, storage_dtype, element_count, little-endian bytes)`.
    The layout mirrors `WeightPackageBuilder` in `src/weights.rs`.
    """
    index_size = sum(28 + len(name.encode()) for name, *_ in entries)
    offset = PACKAGE_HEADER_SIZE + index_size
    data_start = offset
    index = bytearray()
    records = []
    for name, storage_dtype, count, data in entries:
        encoded = name.encode()
        index += struct.pack("<H", len(encoded)) + encoded
        index += bytes([STORAGE_CODES[storage_dtype], 0])
        index += struct.pack("<QQQ", count, offset, len(data))
        records.append({
            "offset": offset,
            "byte_length": len(data),
            "element_count": count,
            "storage_dtype": storage_dtype,
        })
        offset += len(data)
    header = PACKAGE_MAGIC + struct.pack("<IIQ", PACKAGE_VERSION, len(entries), data_start)
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as f:
        f.write(header + bytes(index))
        for *_, data in entries:
            f.write(data)
    return records


class GraphBuilder:
    def __init__(self):
        self.values: list[dict] = []
        self.nodes: list[dict] = []
        self.inputs: list[int] = []
        self.outputs: list[int] = []
        self.used_names: set[str] = set()

    def unique_name(self, name: str) -> str:
        candidate, counter = name, 0
        while candidate in self.used_names:
            counter += 1
            candidate = f"{name}_{counter}"
        self.used_names.add(candidate)
        return candidate

    def add(
        self,
        operation: str,
        inputs: list[int],
        name: str,
        shape: Sequence[int],
        dtype: str,
        attributes: dict | None = None,
        metadata: dict | None = None,
    ) -> int:
        name = self.unique_name(name)
        node_id, value_id = len(self.nodes), len(self.values)
        self.values.append({
            "id": value_id,
            "name": name,
            "producer": node_id,
            "tensor": {
                "dtype": dtype,
                "shape": [int(dim) for dim in shape],
                "layout": None,
                "quantization": None,
                "name": name,
            },
            "data": None,
        })
        self.nodes.append({
            "id": node_id,
            "name": name,
            "operation": operation,
            "inputs": list(inputs),
            "outputs": [value_id],
            "attributes": attributes or {},
            "metadata": metadata or {},
        })
        return value_id

    def shape_of(self, value: int) -> list[int]:
        return self.values[value]["tensor"]["shape"]

    def dtype_of(self, value: int) -> str:
        return self.values[value]["tensor"]["dtype"]

    def document(self, name: str, metadata: dict) -> dict:
        opset = 1
        for node in self.nodes:
            if node["operation"] in OPSET5_OPERATIONS:
                opset = max(opset, 5)
            elif node["operation"] in OPSET3_OPERATIONS:
                opset = max(opset, 3)
            elif node["operation"] in OPSET2_OPERATIONS or (
                # Rank-2+ MatMul is an Opset 2 extension of the shape contract.
                node["operation"] == "MatMul"
                and any(len(self.shape_of(i)) > 2 for i in node["inputs"])
            ):
                opset = max(opset, 2)
        return {
            "format_version": FORMAT_VERSION,
            "opset_version": opset,
            "name": name,
            "metadata": metadata,
            "inputs": self.inputs,
            "outputs": self.outputs,
            "values": self.values,
            "nodes": self.nodes,
        }
