"""Run with plugins/tensorflow/.venv/bin/python -m unittest discover -s tools/testing/conformance/cross_framework -v."""

import json
import os
from pathlib import Path
import runpy
import subprocess
import tempfile
import unittest

import numpy as np
import tensorflow as tf

from tensorflow_models import saved_model


HERE = Path(__file__).resolve().parent
BACKEND_ROOT = Path(os.environ.get("G0_IR_BACKEND_ROOT", HERE.parents[3]))
BACKEND_PLUGINS = BACKEND_ROOT / "plugins"
TORCH = BACKEND_PLUGINS / "pytorch/.venv/bin/python"
TORCH_MODELS = HERE / "pytorch_models.py"
MODES = {"optimized": [], "raw": ["--no-optimize"]}


def fixtures():
    rng = np.random.default_rng(20261217)
    cases = {}
    for case, shapes in {
        "dense": [(2, 64)],
        "cnn": [(2, 2, 7, 8)],
        "dilated": [(2, 2, 9, 10)],
        "attention": [(2, 3, 4), (2, 5, 4), (2, 5, 6)],
        "residual": [(2, 3, 8)],
        "broadcast": [(2, 3, 8), (1, 3, 1)],
    }.items():
        cases[case] = {
            "normal": [rng.standard_normal(s).astype(np.float32) for s in shapes],
            "zeros": [np.zeros(s, np.float32) for s in shapes],
            "ramp": [np.linspace(-2, 2, np.prod(s)).reshape(s).astype(np.float32) for s in shapes],
            "uniform": [rng.uniform(-3, 3, s).astype(np.float32) for s in shapes],
        }
    weights = {name: rng.normal(0, 0.12, shape).astype(np.float32) for name, shape in {
        "w1": (96, 64), "b1": 96, "w2": (8, 96), "b2": 8,
        "kernel": (4, 2, 3, 3), "bias": 4, "group_kernel": (4, 1, 3, 3),
        "scale": 4, "mean": 4, "variance": 4, "gamma": 8, "beta": 8,
    }.items()}
    vocab = weights["w1"].shape[0]
    cases["embedding"] = {
        "normal": [rng.integers(vocab, size=(2, 4), dtype=np.int64)],
        "zeros": [np.zeros((2, 4), dtype=np.int64)],
        "ramp": [np.arange(8, dtype=np.int64).reshape(2, 4)],
        "repeated": [np.array([[0, 1, 0, 1], [vocab - 1] * 4], dtype=np.int64)],
    }
    cases["integer"] = {
        "normal": [np.array([[2**53 + 1, -3], [0, 17]], dtype=np.int64)],
        "zeros": [np.zeros((2, 2), dtype=np.int64)],
    }
    return cases, weights


class ComparisonTests(unittest.TestCase):
    def test_float_integer_and_boolean_outputs(self):
        comparison = ConversionTests("runTest")
        for dtype, values in ((np.float32, [1.0, 2.0]), (np.int64, [2**53 + 1, -3]),
                              (np.int32, [2, -3]), (np.bool_, [True, False])):
            data = np.array(values, dtype=dtype)
            comparison.compare(str(dtype), [data], [data.copy()])
            with self.assertRaises(AssertionError):
                comparison.compare(str(dtype), [data], [np.zeros_like(data)])
        with self.assertRaises(AssertionError):
            comparison.compare("dtype", [np.array([1], dtype=np.int64)],
                               [np.array([1], dtype=np.float32)])

    def test_rust_output_parses_dtype_and_boolean_inputs(self):
        comparison = ConversionTests("runTest")
        comparison.g0_ir = "g0-ir"
        graph = {"inputs": [0], "values": [{"name": "mask"}]}
        expected = [np.array([2**53 + 1], np.int64), np.array([True, False], np.bool_)]
        def command(*args):
            self.assertIn("mask=true,false", args)
            return "a (int64 [1]): [9007199254740993]\nb (bool [2]): [true, false]\n"
        comparison.command = command
        actual = comparison.rust_outputs(graph, [], [np.array([True, False])], expected)
        comparison.compare("typed Rust output", actual, expected)


class ConversionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        tf.config.set_visible_devices([], "GPU")
        if not TORCH.exists():
            message = "PyTorch environment missing; run uv sync --locked --project plugins/pytorch --python 3.14"
            if os.environ.get("G0_IR_REQUIRE_BACKENDS"):
                raise RuntimeError(message)
            raise unittest.SkipTest(message)
        if os.environ.get("G0_IR_BIN"):
            cls.g0_ir = Path(os.environ["G0_IR_BIN"])
        else:
            build = tempfile.TemporaryDirectory()
            cls.addClassCleanup(build.cleanup)
            subprocess.run(["cargo", "build", "--locked", "--bins", "--target-dir", build.name,
                            "-p", "g0-ir", "-p", "g0-ir-pytorch", "-p", "g0-ir-tensorflow"],
                           cwd=BACKEND_ROOT, check=True)
            cls.g0_ir = Path(build.name) / "debug/g0-ir"
        cls.cases, cls.weights = fixtures()

    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.directory = Path(tmp.name)
        self.env = dict(os.environ, KMP_DUPLICATE_LIB_OK="TRUE", OMP_NUM_THREADS="1",
                        TF_NUM_INTRAOP_THREADS="1", TF_NUM_INTEROP_THREADS="1")
        self.env["PATH"] = os.pathsep.join(map(str, [
            os.environ.get("G0_IR_PLUGIN_BIN_DIRS", ""),
            BACKEND_PLUGINS / "pytorch", BACKEND_PLUGINS / "tensorflow", TORCH.parent, os.environ["PATH"],
        ]))

    def command(self, *args):
        result = subprocess.run(args, cwd=self.directory, env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode, 0, f"{args[:3]}\n{result.stderr}")
        return result.stdout

    def torch_outputs(self, variant, sample):
        with np.load(self.directory / f"{variant}-input-{sample}.npz") as arrays:
            return list(arrays.values())

    def rust_outputs(self, graph, flags, inputs, original):
        args = [self.g0_ir, "run", "model.json", *flags]
        self.assertEqual(len(graph["inputs"]), len(inputs))
        for index, value in zip(graph["inputs"], inputs):
            key = graph["values"][index]["name"]
            args.extend(["--input", key + "=" + ",".join(str(item).lower() if isinstance(item, bool) else str(item) for item in value.flatten().tolist())])
        lines = self.command(*args).splitlines()
        self.assertEqual(len(lines), len(original))
        outputs = []
        for line, expected in zip(lines, original):
            label, data = line.rsplit(": ", 1)
            self.assertTrue(label.endswith(f"({expected.dtype.name} {list(expected.shape)})"), label)
            outputs.append(np.asarray(json.loads(data), dtype=expected.dtype).reshape(expected.shape))
        return outputs

    def compare(self, label, actual, expected):
        self.assertEqual(len(actual), len(expected), label)
        for i, (a, b) in enumerate(zip(actual, expected)):
            message = f"{label}, output {i}"
            self.assertEqual(a.shape, b.shape, message)
            self.assertEqual(a.dtype, b.dtype, message)
            if np.issubdtype(a.dtype, np.floating):
                self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all(), message)
                np.testing.assert_allclose(a, b, atol=1e-5, rtol=0, equal_nan=False, err_msg=message)
            elif np.issubdtype(a.dtype, np.integer) or np.issubdtype(a.dtype, np.bool_):
                np.testing.assert_array_equal(a, b, err_msg=message)
            else:
                self.fail(f"{message}: unsupported dtype {a.dtype}")

    def convert(self, case, source, target, original, storage, *options):
        weight_args = (["--weights", f"{source}.girw", "--external-threshold", "1"]
                       if storage == "external" else ["--inline-weights"])
        text = self.command(self.g0_ir, "import", source, *options, "--name", case,
                            *weight_args)
        graph = json.loads(text)
        (self.directory / "model.json").write_text(text)
        if case == "embedding":
            self.assertEqual(graph["values"][graph["inputs"][0]]["tensor"]["dtype"], "int64")
            self.assertTrue({"Gather", "ReduceMean", "ReduceSum"} <= {n["operation"] for n in graph["nodes"]})
        external = [v for v in graph["values"] if (v["data"] or {}).get("kind") == "external"]
        if storage == "external":
            if any(n["operation"] == "Constant" and graph["values"][n["outputs"][0]]["tensor"]["dtype"] == "float32" for n in graph["nodes"]):
                self.assertTrue(external, f"{case}: float constants must be external")
                self.assertTrue((self.directory / f"{source}.girw").is_file())
        else:
            self.assertFalse(external)
        for mode, flags in MODES.items():
            code = self.command(self.g0_ir, target, "model.json", *flags)
            (self.directory / f"{mode}.py").write_text(code)
        if target == "pytorch":
            self.command(TORCH, TORCH_MODELS, *MODES)

        optimized = {}
        for mode, flags in MODES.items():
            if target == "tensorflow":
                model = runpy.run_path(str(self.directory / f"{mode}.py"))["Model"]()
            for sample, inputs in self.cases[case].items():
                with self.subTest(mode=mode, sample=sample):
                    if target == "tensorflow":
                        outputs = model(*map(tf.constant, inputs))
                        if not isinstance(outputs, (tuple, list)):
                            outputs = (outputs,)
                        converted = [x.numpy() for x in outputs]
                    else:
                        converted = self.torch_outputs(mode, sample)
                    rust = self.rust_outputs(graph, flags, inputs, original[sample])
                    self.compare("target vs original", converted, original[sample])
                    self.compare("Rust vs original", rust, original[sample])
                    self.compare("target vs Rust", converted, rust)
                    if mode == "optimized":
                        optimized[sample] = converted, rust
                    elif sample in optimized:
                        self.compare("target raw vs optimized", converted, optimized[sample][0])
                        self.compare("Rust raw vs optimized", rust, optimized[sample][1])

    def check_model(self, case):
        samples = self.cases[case]
        self.env["G0_IR_TEST_CASE"] = case
        np.savez(self.directory / "weights.npz", **self.weights)
        for name, inputs in samples.items():
            np.savez(self.directory / f"input-{name}.npz", *inputs)
        self.command(TORCH, TORCH_MODELS, "original")
        pytorch = {name: self.torch_outputs("original", name) for name in samples}
        loaded = saved_model(case, self.weights, samples["normal"], self.directory / "saved")
        tensorflow = {}
        for name, inputs in samples.items():
            args = {f"input_{i}": tf.constant(x) for i, x in enumerate(inputs)}
            result = loaded.signatures["serving_default"](**args)
            tensorflow[name] = [result[key].numpy() for key in sorted(result)]
            self.compare(f"native models, {name}", pytorch[name], tensorflow[name])

        for storage in ("inline", "external"):
            with self.subTest(direction="PyTorch -> TensorFlow", storage=storage):
                self.convert(case, "pytorch", "tensorflow", pytorch, storage, "--model-script", TORCH_MODELS)
            with self.subTest(direction="TensorFlow -> PyTorch", storage=storage):
                self.convert(case, "tensorflow", "pytorch", tensorflow, storage, "--saved-model", "saved")

    def test_dense(self):
        self.check_model("dense")

    def test_embedding(self):
        self.check_model("embedding")

    def test_integer(self):
        self.check_model("integer")

    def test_cnn(self):
        self.check_model("cnn")

    def test_dilated(self):
        self.check_model("dilated")

    def test_attention(self):
        self.check_model("attention")

    def test_residual(self):
        self.check_model("residual")

    def test_broadcast(self):
        self.check_model("broadcast")
