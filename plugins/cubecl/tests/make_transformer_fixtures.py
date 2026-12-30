"""Write the D5 fixtures: one transformer block with symbolic batch B and
sequence S, from PyTorch and from ONNX, with the same weights.

    plugins/onnx/.venv/bin/python plugins/cubecl/tests/make_transformer_fixtures.py

- transformer-pytorch.json: PyTorch template (export_model, dynamic_dims).
- transformer.onnx: the same block as an ONNX graph (opset 18) with the
  module's weights. Head reshapes use `Reshape` with zeros that copy B and S;
  it covers the importer's Reshape path with copied extents, while
  torch.onnx.export computes the targets with Shape, Gather, Unsqueeze and
  Concat. The script checks both ONNX graphs against the module with ONNX
  Runtime.
- transformer-onnx.json: runtime version 1 envelope from the ONNX importer.
- transformer-torch.onnx, transformer-torch-onnx.json: the module exported by
  torch.onnx.export (opset 18, IR 8, dynamic B and S) and its import.
"""
import json
import math
import sys
import warnings
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto as T, helper as h, numpy_helper as nh
from torch import nn

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT / "plugins/pytorch"))
sys.path.insert(0, str(ROOT / "plugins/onnx"))
from torch_to_g0_ir import export_model  # noqa: E402
from import_model import import_graph  # noqa: E402

OUT = Path(__file__).resolve().parent / "fixtures"


class Block(nn.Module):
    """The unmasked multi-head block of REQ-CUBECL-013."""

    def __init__(self, width=8, heads=2):
        super().__init__()
        self.norm1, self.norm2 = nn.LayerNorm(width), nn.LayerNorm(width)
        self.query, self.key, self.value = (nn.Linear(width, width) for _ in range(3))
        self.projection = nn.Linear(width, width)
        self.expand, self.contract = nn.Linear(width, 2 * width), nn.Linear(2 * width, width)
        self.heads, self.head = heads, width // heads

    def forward(self, x):
        b, s, w = x.shape
        n = self.norm1(x)
        q = self.query(n).reshape(b, s, self.heads, self.head).permute(0, 2, 1, 3)
        k = self.key(n).reshape(b, s, self.heads, self.head).permute(0, 2, 3, 1)
        v = self.value(n).reshape(b, s, self.heads, self.head).permute(0, 2, 1, 3)
        scores = torch.matmul(q, k) / math.sqrt(self.head)
        context = torch.matmul(torch.softmax(scores, dim=-1), v)
        h = x + self.projection(context.permute(0, 2, 1, 3).reshape(b, s, w))
        return h + self.contract(torch.relu(self.expand(self.norm2(h))))


def onnx_block(model):
    weights, nodes = [], []

    def weight(name, tensor):
        array = tensor.detach().numpy()
        weights.append(nh.from_array(array if array.dtype == np.int64 else array.astype(np.float32), name))
        return name

    def node(op, inputs, output, **attrs):
        nodes.append(h.make_node(op, inputs, [output], name=output, **attrs))
        return output

    def linear(name, x, layer):
        w = weight(name + ".weight", layer.weight.T.contiguous())
        b = weight(name + ".bias", layer.bias)
        return node("Add", [node("MatMul", [x, w], name + ".matmul"), b], name)

    def norm(name, x, layer):
        return node("LayerNormalization", [x, weight(name + ".scale", layer.weight),
                                           weight(name + ".bias", layer.bias)],
                    name, axis=-1, epsilon=layer.eps)

    split = weight("split", torch.tensor([0, 0, model.heads, model.head], dtype=torch.int64))
    merge = weight("merge", torch.tensor([0, 0, model.heads * model.head], dtype=torch.int64))
    root = weight("root", torch.tensor(math.sqrt(model.head)))
    n = norm("norm1", "x", model.norm1)

    def heads(name, layer, perm):
        y = node("Reshape", [linear(name, n, layer), split], name + ".split")
        return node("Transpose", [y], name + ".heads", perm=perm)

    q = heads("query", model.query, [0, 2, 1, 3])
    k = heads("key", model.key, [0, 2, 3, 1])
    v = heads("value", model.value, [0, 2, 1, 3])
    scores = node("Div", [node("MatMul", [q, k], "scores"), root], "scaled")
    context = node("MatMul", [node("Softmax", [scores], "attention", axis=-1), v], "context")
    joined = node("Transpose", [context], "joined", perm=[0, 2, 1, 3])
    joined = node("Reshape", [joined, merge], "merged")
    h1 = node("Add", ["x", linear("projection", joined, model.projection)], "residual1")
    f = node("Relu", [linear("expand", norm("norm2", h1, model.norm2), model.expand)], "relu")
    node("Add", [h1, linear("contract", f, model.contract)], "y")
    graph = h.make_graph(nodes, "transformer",
                         [h.make_tensor_value_info("x", T.FLOAT, ["B", "S", 8])],
                         [h.make_tensor_value_info("y", T.FLOAT, ["B", "S", 8])], weights)
    return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 18)])


def main():
    OUT.mkdir(exist_ok=True)
    torch.manual_seed(13)
    model = Block().eval()
    example = torch.randn(2, 3, 8)
    export_model(model, (example,), graph_name="transformer",
                 output_path=OUT / "transformer-pytorch.json",
                 dynamic_dims={"B": [(0, 0)], "S": [(0, 1)]})
    path = OUT / "transformer.onnx"
    exported = onnx_block(model)
    onnx.checker.check_model(exported)
    onnx.save(exported, path)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for b, s in ((1, 3), (4, 7), (2, 1)):
        x = torch.randn(b, s, 8)
        with torch.no_grad():
            expected = model(x).numpy()
        actual = session.run(None, {"x": x.numpy()})[0]
        np.testing.assert_allclose(actual, expected, rtol=1e-5, atol=1e-5)
    envelope = import_graph(exported)
    (OUT / "transformer-onnx.json").write_text(json.dumps(envelope, indent=1) + "\n")
    path = OUT / "transformer-torch.onnx"
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        torch.onnx.export(model, (example,), str(path), input_names=["x"], output_names=["y"],
                          dynamic_axes={"x": {0: "B", 1: "S"}}, opset_version=18, dynamo=False)
    session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    for b, s in ((1, 3), (4, 7), (2, 1)):
        x = torch.randn(b, s, 8)
        with torch.no_grad():
            expected = model(x).numpy()
        np.testing.assert_allclose(session.run(None, {"x": x.numpy()})[0], expected, rtol=1e-5, atol=1e-5)
    envelope = import_graph(onnx.load(path))
    (OUT / "transformer-torch-onnx.json").write_text(json.dumps(envelope, indent=1) + "\n")


if __name__ == "__main__":
    main()
