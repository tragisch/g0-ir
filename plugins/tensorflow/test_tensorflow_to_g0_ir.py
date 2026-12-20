"""Run with plugins/tensorflow/.venv/bin/python -m unittest discover -s plugins/tensorflow -v."""

import json
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from tensorflow_to_g0_ir import UnsupportedOperation, export_model, export_saved_model


PLUGIN = Path(__file__).resolve().parent
ROOT = PLUGIN.parents[1]
G0_IR = Path(os.environ.get("G0_IR_BIN", ROOT / "target/debug/g0-ir")).resolve()


class ImportTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.config.set_visible_devices([], "GPU")
        if "G0_IR_BIN" not in os.environ:
            subprocess.run(["cargo", "build", "--locked", "--bin", "g0-ir"], cwd=ROOT, check=True)

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.path = self.directory / "model.g0-ir.json"

    def test_importer_rejects_unpinned_tensorflow(self):
        code = ("import sys, tensorflow as tf; "
                f"sys.path.insert(0, {str(PLUGIN)!r}); "
                "tf.__version__ = '2.22.1'; import tensorflow_to_g0_ir")
        result = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertIn("requires tensorflow==2.22.0", result.stderr)

    def cli(self, *args):
        env = dict(os.environ, PATH=str(PLUGIN) + os.pathsep + os.environ["PATH"])
        result = subprocess.run([G0_IR, "import", "tensorflow", *args], env=env,
                                cwd=self.directory, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        return json.loads(result.stdout)

    def compare(self, graph, inputs, expected):
        self.path.write_text(json.dumps(graph))
        cmd = [G0_IR, "run", self.path, "--weights", self.directory]
        self.assertEqual(len(inputs), len(graph["inputs"]))
        for idx, value in zip(graph["inputs"], inputs):
            key = graph["values"][idx]["name"]
            cmd.extend(["--input", key + "=" + ",".join(map(str, value.numpy().flatten().tolist()))])
        result = subprocess.run(cmd, capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), len(expected))
        self.assertEqual(len(lines), len(graph["outputs"]))
        for i, (line, reference) in enumerate(zip(lines, expected)):
            details, data = line.rsplit(": ", 1)
            self.assertTrue(details.endswith(f"({reference.dtype.name} {reference.shape.as_list()})"), details)
            actual = np.array(json.loads(data), dtype=reference.dtype.as_numpy_dtype)
            expected_values = reference.numpy().flatten()
            if reference.dtype.is_integer:
                np.testing.assert_array_equal(actual, expected_values)
                continue
            np.testing.assert_allclose(actual, expected_values, rtol=0, atol=1e-5, equal_nan=False)
            print(self._testMethodName, i, "max abs error", np.max(np.abs(actual - expected_values)))

    def test_saved_signature_with_dynamic_batch_multiple_inputs_and_outputs(self):
        model = tf.Module()
        model.weight = tf.Variable([[1., -2.], [3., 1.], [0.25, 0.5]])
        spec = tf.TensorSpec([None, 3], tf.float32)

        @tf.function(input_signature=[spec, spec])
        def serve(z, a):
            y = tf.matmul(z - a, model.weight)
            return {"scores": tf.nn.softmax(y), "raw": y}

        saved = self.directory / "saved"
        tf.saved_model.save(model, str(saved), signatures={"predict": serve})
        with self.assertRaisesRegex(ValueError, "signature .* not found"):
            export_saved_model(saved)
        with self.assertRaisesRegex(ValueError, "input-shape"):
            export_saved_model(saved, signature="predict")
        graph = self.cli("--saved-model", saved, "--signature", "predict",
                         "--input-shape", "z=2,3", "--input-shape", "a=2,3",
                         "--external-threshold", "1", "--weights", "weights.girw")
        self.assertEqual([graph["values"][i]["name"] for i in graph["inputs"]], ["a", "z"])
        self.assertEqual([graph["metadata"][f"output_{i}"] for i in range(2)], ["raw", "scores"])
        self.assertTrue((self.directory / "weights.girw").is_file())
        a = tf.constant([[1., 0., 2.], [-1., 1., 3.]])
        z = tf.constant([[2., 1., 3.], [0., 1., 2.]])
        self.compare(graph, [a, z], [serve(z, a)[k] for k in ("raw", "scores")])

    def test_nested_dictionary_outputs_preserve_paths_and_values(self):
        def model(x):
            return {"z": [x + 1, {"b": x * 3}], "a": x - 2}

        x = tf.constant([1., 4.])
        graph = export_model(model, (x,))
        self.assertEqual([graph["metadata"][f"output_{i}"] for i in range(3)],
                         ["a", "z/0", "z/1/b"])
        values = model(x)
        self.compare(graph, [x], [values["a"], values["z"][0], values["z"][1]["b"]])

    def test_integer_ids_and_gather(self):
        table = tf.Variable(tf.reshape(tf.range(24, dtype=tf.float32), [2, 4, 3]))

        def lookup(ids):
            x = tf.gather(table, ids, axis=-2)
            return tf.reduce_sum(x, [0, -1]), tf.reduce_mean(x, 1, keepdims=True)

        for dtype in (tf.int32, tf.int64):
            with self.subTest(dtype=dtype.name):
                ids = tf.constant([[2, 1], [0, 2]], dtype)
                graph = export_model(lookup, (ids,), weights_path=self.directory / "table.girw",
                                     external_threshold=1)
                self.assertEqual(graph["values"][graph["inputs"][0]]["tensor"]["dtype"], dtype.name)
                self.assertIn("Gather", [n["operation"] for n in graph["nodes"]])
                self.compare(graph, [ids], lookup(ids))

    def test_integer_table_and_constant_indices_preserve_precision(self):
        def select(table):
            return tf.gather(tf.transpose(table), tf.constant([1, 0], tf.int32))

        table = tf.constant([[2**54 + 1, -3], [9, 2**40 + 7]], tf.int64)
        graph = export_model(select, (table,), weights_path=self.directory / "table.girw",
                             external_threshold=1)
        self.assertFalse((self.directory / "table.girw").exists())
        self.compare(graph, [table], [select(table)])

    def test_batched_gather_is_rejected(self):
        with self.assertRaisesRegex(UnsupportedOperation, "batch_dims"):
            export_model(lambda x, i: tf.gather(x, i, batch_dims=1),
                         (tf.zeros([2, 4]), tf.zeros([2, 1], tf.int32)))

    def test_keras_cnn_same_padding_and_batch_norm(self):
        tf.keras.utils.set_random_seed(38)
        model = tf.keras.Sequential([
            tf.keras.layers.Input((6, 5, 2)),
            tf.keras.layers.Conv2D(3, 3, strides=2, padding="same"),
            tf.keras.layers.BatchNormalization(),
            tf.keras.layers.ReLU(),
            tf.keras.layers.AveragePooling2D(2, strides=2, padding="same"),
            tf.keras.layers.Flatten(),
            tf.keras.layers.Dense(3, activation="softmax"),
        ])
        x = tf.reshape(tf.linspace(-1., 1., 120), [2, 6, 5, 2])
        graph = export_model(model, (x,))
        self.assertTrue(any(node["operation"] == "Conv2D" for node in graph["nodes"]))
        self.compare(graph, [x], [model(x, training=False)])

    def test_script_and_transposed_batched_matmul(self):
        script = self.directory / "model.py"
        script.write_text("""
import tensorflow as tf
print("stdout from user code")
GRAPH_NAME = "attention"
def get_model():
    def model(x):
        return tf.nn.softmax(tf.matmul(x, x, transpose_b=True) * 0.5, axis=-1)
    return model, (tf.zeros([2, 3, 4]),)
""")
        graph = self.cli("--model-script", script, "--inline-weights", "-o", self.path)
        self.assertEqual(graph["name"], "attention")
        self.assertEqual(graph["opset_version"], 2)
        self.assertEqual(json.loads(self.path.read_text())["outputs"], graph["outputs"])
        x = tf.reshape(tf.linspace(-1., 2., 24), [2, 3, 4])
        self.compare(graph, [x], [tf.nn.softmax(tf.matmul(x, x, transpose_b=True) * 0.5)])

    def test_layer_norm_silu_and_fully_masked_rows(self):
        norm = tf.keras.layers.LayerNormalization()

        def compute(x):
            mask = tf.reduce_all(tf.equal(x, -10.), axis=-1, keepdims=True)
            return tf.nn.silu(norm(x)), tf.where(mask, 0., tf.nn.softmax(x)), tf.nn.relu6(x)

        x = tf.constant([[-10., -10., -10.], [-1., 0.5, 7.]])
        graph = export_model(compute, (x,))
        self.compare(graph, [x], compute(x))

    def test_builtin_and_deterministic_weight_package(self):
        graph = self.cli("--builtin", "tinymodel")
        self.assertEqual(graph["opset_version"], 1)
        self.assertTrue((self.directory / "tinymodel.girw").is_file())
        tf.keras.utils.set_random_seed(42)
        model = tf.keras.Sequential([tf.keras.layers.Dense(200, activation="relu"),
                                     tf.keras.layers.Dense(10, activation="softmax")])
        x = tf.reshape(tf.linspace(-1., 1., 100), [1, 100])
        self.compare(graph, [x], [model(x)])
        graph2 = export_model(model, (x,), weights_path=self.directory / "copy.girw")
        self.assertEqual((self.directory / "tinymodel.girw").read_bytes(),
                         (self.directory / "copy.girw").read_bytes())
        self.compare(graph2, [x], [model(x)])

    def test_unsupported_operation_and_dtype_are_diagnostic(self):
        with self.assertRaisesRegex(UnsupportedOperation, "Floor"):
            export_model(tf.floor, (tf.zeros([1, 2]),), output_path=self.path)
        with self.assertRaisesRegex(UnsupportedOperation, "float64"):
            export_model(tf.identity, (tf.zeros([2], tf.float64),))
        self.assertFalse(self.path.exists())
