import tempfile
import unittest
from pathlib import Path

import numpy as np
import onnx
from onnx import helper as h, numpy_helper as nh, TensorProto as T

from model_files import load_checked_model, write_checked_model


def fixture():
    x = h.make_tensor_value_info("X", T.FLOAT, [2])
    y = h.make_tensor_value_info("Y", T.FLOAT, [2])
    graph = h.make_graph([h.make_node("Add", ["X", "W"], ["Y"])], "add", [x], [y],
                         [nh.from_array(np.array([1, 2], np.float32), "W")])
    return h.make_model(graph, ir_version=10, opset_imports=[h.make_opsetid("", 18)])


class ModelFilesTest(unittest.TestCase):
    def test_roundtrip_inline_and_external(self):
        for external in (False, True):
            with self.subTest(external=external), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                original = fixture()
                path = write_checked_model(original, root, external=external)
                loaded = load_checked_model(path)
                np.testing.assert_array_equal(nh.to_array(loaded.graph.initializer[0]),
                                              nh.to_array(original.graph.initializer[0]))
                loaded.graph.initializer[0].ClearField("data_location")
                self.assertEqual(loaded, original)
                self.assertEqual((root / "model.data").exists(), external)
                original_bytes = path.read_bytes()
                with self.assertRaises(FileExistsError):
                    write_checked_model(original, root, external=external)
                self.assertEqual(path.read_bytes(), original_bytes)

    def test_invalid_export_does_not_publish(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            invalid = fixture()
            invalid.graph.name = ""
            with self.assertRaises(onnx.checker.ValidationError):
                write_checked_model(invalid, root, external=True)
            self.assertEqual(list(root.iterdir()), [])

    def test_invalid_external_data_is_rejected_before_loading(self):
        for case in ("missing", "truncated", "outside", "length"):
            with self.subTest(case=case), tempfile.TemporaryDirectory() as directory:
                root = Path(directory)
                path = write_checked_model(fixture(), root, external=True)
                raw = onnx.load(path, load_external_data=False)
                data = root / "model.data"
                if case == "missing":
                    data.unlink()
                elif case == "truncated":
                    data.write_bytes(b"abc")
                elif case == "outside":
                    next(e for e in raw.graph.initializer[0].external_data if e.key == "location").value = "../outside.data"
                else:
                    next(e for e in raw.graph.initializer[0].external_data if e.key == "length").value = "1"
                onnx.save(raw, path)
                with self.assertRaises(onnx.checker.ValidationError):
                    load_checked_model(path)
