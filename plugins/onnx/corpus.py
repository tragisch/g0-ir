"""Generate and verify the ONNX P0 corpus (project-authored, MIT)."""
import argparse
from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile

import numpy as np
import onnx
import onnxruntime as ort
import torch
from onnx import TensorProto as T, helper as h, numpy_helper as nh

OPSET = 18
IR = 10


def value(name, shape, dtype=T.FLOAT):
    return h.make_tensor_value_info(name, dtype, shape)


def model(name, nodes, inputs, outputs, weights=()):
    return h.make_model(h.make_graph(nodes, name, inputs, outputs, list(weights)),
                        ir_version=IR, opset_imports=[h.make_opsetid("", OPSET)])


def array(shape):
    return (np.arange(np.prod(shape), dtype=np.float32) / 10 - 1).reshape(shape)


class Attention(torch.nn.Module):
    def forward(self, x, y):
        scores = torch.matmul(x, y.transpose(-1, -2)) * 0.5
        return torch.matmul(torch.softmax(scores, dim=-1), y)


def generate(root):
    root.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(7)
    cases = {}

    def save(name, m, feeds, expected, external=False):
        path = root / (name + ".onnx")
        if external:
            data = root / (name + ".data")
            data.unlink(missing_ok=True)
            onnx.save_model(m, path, save_as_external_data=True,
                            location=data.name, size_threshold=0)
        else:
            onnx.save_model(m, path)
        cases[name] = (feeds, expected)

    def exported(name, module, feeds, axes):
        module.eval()
        inputs = list(feeds[0])
        with torch.no_grad():
            expected = [[module(*(torch.from_numpy(a) for a in f.values())).numpy()]
                        for f in feeds]
        path = root / (name + ".onnx")
        torch.onnx.export(module, tuple(torch.from_numpy(a) for a in feeds[0].values()),
                          path, input_names=inputs, output_names=["Y"],
                          dynamic_axes=axes, opset_version=OPSET, dynamo=False)
        m = onnx.load(path)
        m.ir_version = IR
        save(name, m, feeds, expected)

    mlp = torch.nn.Sequential(torch.nn.Linear(4, 8), torch.nn.ReLU(), torch.nn.Linear(8, 3))
    exported("mlp", mlp, [{"X": array((2, 4))}], None)
    exported("cnn", torch.nn.Sequential(torch.nn.Conv2d(1, 2, 3, padding=1), torch.nn.ReLU()),
             [{"X": array((2, 1, 4, 4))}], None)
    exported("attention", Attention(), [{"X": array((b, s, 4)), "V": array((b, s, 4))}
             for b, s in ((1, 3), (4, 7), (2, 1), (1, 3))],
             {n: {0: "B", 1: "S"} for n in ("X", "V", "Y")})
    w = array((4, 3))
    weights = [nh.from_array(w, "W")]
    f = [{"X": array((b, 4))} for b in (1, 3)]
    save("external", model("external", [h.make_node("MatMul", ["X", "W"], ["Y"])],
         [value("X", ["B", 4])], [value("Y", ["B", 3])], weights), f,
         [[x["X"] @ w] for x in f], external=True)
    nodes = [h.make_node("Shape", ["X"], ["s"]),
             h.make_node("Gather", ["s", "idx"], ["b"], axis=0),
             h.make_node("Concat", ["b", "tail"], ["target"], axis=0),
             h.make_node("Reshape", ["X", "target"], ["Y"], allowzero=0)]
    f = [{"X": array((b, s, 4))} for b, s in ((1, 3), (2, 5))]
    save("shape", model("shape", nodes, [value("X", ["B", "S", 4])],
         [value("Y", ["B", None]), value("s", [3], T.INT64)],
         [nh.from_array(np.array([0], np.int64), "idx"),
          nh.from_array(np.array([-1], np.int64), "tail")]), f,
         [[x["X"].reshape(x["X"].shape[0], -1), np.array(x["X"].shape, np.int64)] for x in f])
    for name, dim, sizes in [("zero", 0, [0]), ("unknown", None, [0, 2])]:
        f = [{"X": array((b, 4))} for b in sizes]
        save(name, model(name, [h.make_node("Identity", ["X"], ["Y"])],
             [value("X", [dim, 4])], [value("Y", [dim, 4])]), f, [[x["X"]] for x in f])
    f = [{"A": np.array([1, 2], np.int64), "B": np.array([1, 3], np.int64)}]
    save("typed", model("typed", [h.make_node("Equal", ["A", "B"], ["Y"]),
         h.make_node("Add", ["A", "B"], ["Z"])],
         [value(n, [2], T.INT64) for n in ("A", "B")],
         [value("Y", [2], T.BOOL), value("Z", [2], T.INT64)]), f,
         [[f[0]["A"] == f[0]["B"], f[0]["A"] + f[0]["B"]]])
    then = h.make_graph([h.make_node("Identity", ["X"], ["a"])], "then", [], [value("a", [2])])
    other = h.make_graph([h.make_node("Neg", ["X"], ["b"])], "else", [], [value("b", [2])])
    f = [{"X": array((2,)), "cond": np.array(c)} for c in (True, False)]
    save("conditional", model("conditional", [h.make_node("If", ["cond"], ["Y"],
         then_branch=then, else_branch=other)], [value("X", [2]), value("cond", [], T.BOOL)],
         [value("Y", [2])]), f, [[x["X"] if x["cond"] else -x["X"]] for x in f])
    return cases


def verify(root, cases):
    inventory = {}
    for name, (feeds, expected) in cases.items():
        path = root / (name + ".onnx")
        onnx.checker.check_model(path, full_check=True)
        m = onnx.load(path, load_external_data=False)
        assert m.ir_version == IR and [(x.domain, x.version) for x in m.opset_import] == [("", OPSET)]
        session = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
        for i, (f, answers) in enumerate(zip(feeds, expected, strict=True)):
            outputs = session.run(None, f)
            for actual, answer in zip(outputs, answers, strict=True):
                assert actual.dtype == answer.dtype and actual.shape == answer.shape
                if actual.dtype.kind == "f":
                    np.testing.assert_allclose(actual, answer, rtol=1e-5, atol=1e-5)
                else:
                    np.testing.assert_array_equal(actual, answer)
            np.savez(root / f"{name}-{i}.npz", **f,
                     **{f"expected_{j}": a for j, a in enumerate(answers)})
        inferred = onnx.shape_inference.infer_shapes(onnx.load(path))
        inventory[name] = {"operators": [{"op": n.op_type, "attributes": [str(a) for a in n.attribute]}
                                         for n in m.graph.node],
                           "ports": [str(v) for v in (*m.graph.input, *m.graph.output)],
                           "initializers": [{"name": t.name, "dtype": T.DataType.Name(t.data_type),
                                             "shape": list(t.dims),
                                             "external": t.data_location == T.EXTERNAL}
                                            for t in m.graph.initializer],
                           "inferred": [str(v) for v in inferred.graph.value_info], "cases": len(feeds)}
    for name, feed in [("zero", {"X": array((2, 4))}), ("shape", {"X": array((2, 4))})]:
        session = ort.InferenceSession(str(root / (name + ".onnx")), providers=["CPUExecutionProvider"])
        try:
            session.run(None, feed)
        except ort.capi.onnxruntime_pybind11_state.InvalidArgument:
            pass
        else:
            raise AssertionError(f"{name} accepted an invalid shape")
    (root / "inventory.json").write_text(json.dumps(inventory, indent=2) + "\n")
    print(f"Verified {len(cases)} models, {sum(len(f) for f, _ in cases.values())} input cases and 2 invalid inputs")


def verify_external_data(root):
    """Check the pinned official package before relying on its file checks."""
    for case in ("missing", "truncated", "outside", "length"):
        with tempfile.TemporaryDirectory() as directory:
            folder = Path(directory)
            m = onnx.load(root / "external.onnx", load_external_data=False)
            entries = {entry.key: entry for entry in m.graph.initializer[0].external_data}
            data = folder / "external.data"
            if case == "truncated":
                data.write_bytes(b"abc")
            elif case == "outside":
                entries["location"].value = "../external.data"
            elif case == "length":
                data.write_bytes(bytes(96))
                entries["length"].value = "1"
            path = folder / "model.onnx"
            onnx.save(m, path)
            try:
                onnx.checker.check_model(path, full_check=True)
            except onnx.checker.ValidationError:
                continue
            raise AssertionError(f"Checker accepted {case} external data")
    print("Rejected four invalid external-data cases")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    versions = (sys.version_info[:3], onnx.__version__, ort.__version__,
                np.__version__, version("torch"))
    assert versions == ((3, 14, 7), "1.24.0", "1.32.0", "2.5.5", "2.14.1"), versions
    verify(args.output, generate(args.output))
    verify_external_data(args.output)
