"""Exercise the normal G0-IR plugin entry points with independent runtimes."""
import json
import os
from pathlib import Path
import subprocess as sp
import sys
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort

from export_model import NUMPY_TYPES

ROOT = Path(__file__).resolve().parents[2]
CORPUS = ROOT / "crates/g0-ir/tests/fixtures/conformance"


def run_onnx(path, feeds):
    options = ort.SessionOptions()
    options.intra_op_num_threads = 1
    options.inter_op_num_threads = 1
    session = ort.InferenceSession(str(path), options, providers=["CPUExecutionProvider"])
    return session.run(None, feeds)


class CliTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cli = os.environ.get("G0_IR_CLI") or os.environ.get("G0_IR_BIN")
        corpus = os.environ.get("G0_IR_ONNX_CORPUS")
        if not cli:
            raise RuntimeError("set G0_IR_CLI to the built G0-IR executable")
        if not corpus:
            from corpus import generate, verify
            directory = tempfile.TemporaryDirectory()
            cls.addClassCleanup(directory.cleanup)
            corpus = Path(directory.name)
            verify(corpus, generate(corpus))
        cls.cli, cls.corpus = Path(cli), Path(corpus)

    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        self.env = dict(os.environ, PATH=str(self.root) + os.pathsep + os.environ["PATH"])
        for name, function in [("g0-ir-onnx", "export_main"), ("g0-ir-import-onnx", "import_main")]:
            path = self.root / name
            path.write_text(f"#!{sys.executable}\nimport sys\nsys.path.insert(0, {str(Path(__file__).parent)!r})\nfrom cli import {function}\nraise SystemExit({function}())\n")
            path.chmod(0o755)

    def cli_run(self, *args, ok=True):
        result = sp.run([self.cli, *map(str, args)], env=self.env, text=True, capture_output=True)
        self.assertEqual(result.returncode == 0, ok, result.stderr)
        return result

    def verify_outputs(self, graph_path, feeds, answers, flags=()):
        graph = json.loads(graph_path.read_text())
        runtime = "runtime_version" in graph
        scan = graph.get("runtime_version") == 2
        if runtime and not scan:
            graph = graph["graph"]
        args = []
        for name, a in feeds.items():
            if runtime:
                args += ["--shape", name + "=" + ",".join(map(str, a.shape))]
            args += ["--input", name + "=" + ",".join(str(v).lower() for v in a.reshape(-1))]
        result = self.cli_run("run", graph_path, *flags, *args)
        lines = result.stdout.splitlines()
        self.assertEqual(len(lines), len(answers))
        for line, i, expected in zip(lines, graph["outputs"], answers, strict=True):
            v = {"name": i, "tensor": {"dtype": "float32"}} if scan else graph["values"][i]
            t = v["tensor"]
            shape = list(expected.shape) if runtime else t["shape"]
            prefix = f"{v['name']} ({t['dtype']} {shape}): "
            self.assertTrue(line.startswith(prefix), line)
            if expected.dtype.kind == "f":
                actual = np.fromstring(line[len(prefix)+1:-1], sep=",", dtype=expected.dtype)
                np.testing.assert_allclose(actual, expected.reshape(-1), rtol=1e-5, atol=1e-5)
            else:
                actual = np.asarray(json.loads(line[len(prefix):]), dtype=expected.dtype)
                np.testing.assert_array_equal(actual, expected.reshape(-1))
            self.assertEqual(shape, list(expected.shape))
            self.assertEqual(np.dtype(NUMPY_TYPES[t["dtype"]]), expected.dtype)

    def test_import_export_roundtrip(self):
        for name in ("mlp", "cnn", "typed", "zero"):
            source = self.corpus / (name + ".onnx")
            original = onnx.load(source)
            feeds_file = np.load(self.corpus / (name + "-0.npz"))
            feeds = {v.name: feeds_file[v.name] for v in original.graph.input}
            answers = run_onnx(source, feeds)
            for flags in ([], ["--no-optimize"]):
                with self.subTest(model=name, flags=flags):
                    graph = self.root / (name + "-" + str(len(flags)) + ".json")
                    graph.write_text(self.cli_run("import", "onnx", source).stdout)
                    self.cli_run("check", graph)
                    self.verify_outputs(graph, feeds, answers, flags)
                    target = self.root / (name + "-" + str(len(flags)))
                    result = self.cli_run("onnx", graph, "--out", target, *flags, "--", "--external")
                    self.assertEqual(result.stdout.strip(), "")
                    exported = target / "model.onnx"
                    actual = onnx.load(exported)
                    self.assertEqual([x.name for x in actual.graph.input], [x.name for x in original.graph.input])
                    self.assertEqual([x.name for x in actual.graph.output], [x.name for x in original.graph.output])
                    for a, b in zip(run_onnx(exported, feeds), answers, strict=True):
                        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
                        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5) if a.dtype.kind == "f" else np.testing.assert_array_equal(a, b)
                    graph2 = target / "reimport.json"
                    graph2.write_text(self.cli_run("import", "onnx", exported).stdout)
                    self.verify_outputs(graph2, feeds, answers, flags)

    def test_static_inline_roundtrip(self):
        for name in ("mlp", "cnn"):
            source = self.corpus / (name + ".onnx")
            model = onnx.load(source)
            graph = self.root / (name + ".json")
            graph.write_text(self.cli_run("import", "onnx", source).stdout)
            with np.load(self.corpus / (name + "-0.npz")) as data:
                feeds = {v.name: data[v.name] for v in model.graph.input}
            expected = run_onnx(source, feeds)
            self.verify_outputs(graph, feeds, expected)
            target = self.root / name
            self.cli_run("onnx", graph, "--out", target)
            self.assertEqual(list(target.iterdir()), [target / "model.onnx"])
            exported = onnx.load(target / "model.onnx")
            self.assertEqual([x.name for x in exported.graph.input], [x.name for x in model.graph.input])
            self.assertEqual([x.name for x in exported.graph.output], [x.name for x in model.graph.output])
            for actual, answer in zip(run_onnx(target / "model.onnx", feeds), expected, strict=True):
                np.testing.assert_allclose(actual, answer, rtol=1e-5, atol=1e-5)
            reimported = target / "reimport.json"
            reimported.write_text(self.cli_run("import", "onnx", target / "model.onnx").stdout)
            self.verify_outputs(reimported, feeds, expected)

    def test_capability_and_failures(self):
        profile = json.loads(self.cli_run("capabilities", "onnx").stdout)
        self.assertEqual(profile["backend"], "onnx")
        self.assertFalse(profile["supports_external_weights"])
        self.assertEqual(profile["g0_ir"]["runtime_versions"], [1, 2])
        for name in ("conditional",):
            result = self.cli_run("import", "onnx", self.corpus / (name + ".onnx"), ok=False)
            self.assertEqual(result.stdout, "")
            self.assertIn("unsupported", result.stderr)
        graph = CORPUS / "dense_linear.g0-ir.json"
        self.assertIn("--out", self.cli_run("onnx", graph, ok=False).stderr)
        target = self.root / "existing"
        self.cli_run("onnx", graph, "--out", target)
        before = (target / "model.onnx").read_bytes()
        self.cli_run("onnx", graph, "--out", target, ok=False)
        self.assertEqual(before, (target / "model.onnx").read_bytes())
        missing = sp.run([sys.executable, "-ES", str(Path(__file__).parent / "cli.py"), "--capabilities"],
                         text=True, capture_output=True)
        self.assertNotEqual(missing.returncode, 0)
        self.assertEqual(missing.stdout, "")
        self.assertIn("No module named", missing.stderr)

    def test_external_weights_both_formats(self):
        # Stage an ONNX external-data variant of the concrete framework model.
        source = self.root / "external.onnx"
        onnx.save_model(onnx.load(self.corpus / "mlp.onnx"), source,
                        save_as_external_data=True, location="external.data", size_threshold=0)
        graph_path = self.root / "external.json"
        graph_path.write_text(self.cli_run("import", "onnx", source).stdout)
        feeds_file = np.load(self.corpus / "mlp-0.npz")
        feeds = {"X": feeds_file["X"]}
        answers = run_onnx(source, feeds)
        self.verify_outputs(graph_path, feeds, answers)

        # Use the same GIRW writer as the existing Python frontends.
        sys.path.insert(0, str(ROOT / "plugins"))
        self.addCleanup(sys.path.pop, 0)
        from g0_ir_frontend import write_weight_package
        graph = json.loads(graph_path.read_text())
        constants = [v for v in graph["values"] if v.get("data") and v["data"]["storage_dtype"] == "float32"]
        self.assertTrue(constants)
        entries = [(v["name"], "float32", len(v["data"]["values"]),
                    np.asarray(v["data"]["values"], dtype="<f4").tobytes()) for v in constants]
        records = write_weight_package(self.root / "weights.girw", entries)
        for value, record in zip(constants, records, strict=True):
            value["data"] = {**record, "kind": "external", "package": "weights.girw"}
        graph_path.write_text(json.dumps(graph))
        for flags in ([], ["--no-optimize"]):
            self.verify_outputs(graph_path, feeds, answers, ["--weights", str(self.root), *flags])
            target = self.root / f"girw-export-{len(flags)}"
            self.cli_run("onnx", graph_path, "--weights", self.root, "--out", target, *flags)
            np.testing.assert_allclose(run_onnx(target / "model.onnx", feeds)[0], answers[0],
                                       atol=1e-5, rtol=1e-5)
        (self.root / "weights.girw").unlink()
        result = self.cli_run("onnx", graph_path, "--weights", self.root,
                              "--out", self.root / "missing", ok=False)
        self.assertEqual(result.stdout, "")

    def test_static_conformance_split(self):
        cases = json.loads((CORPUS / "manifest.json").read_text())["cases"]
        verdicts = json.loads((Path(__file__).parent / "conformance-verdicts.json").read_text())
        self.assertEqual(set(verdicts), {case["name"] for case in cases})
        for case in cases:
            path = CORPUS / case["graph"]
            graph = json.loads(path.read_text())
            for key, flags in (("optimized", []), ("unoptimized", ["--no-optimize"])):
                with self.subTest(case=case["name"], mode=key):
                    accepted = verdicts[case["name"]][key] == "accepted"
                    target = self.root / case["name"] / key
                    self.cli_run("onnx", path, "--weights", CORPUS, "--out", target, *flags, ok=accepted)
                    if not accepted:
                        self.assertFalse((target / "model.onnx").exists())
                        continue
                    feeds = {}
                    for j, i in enumerate(graph["inputs"]):
                        v = graph["values"][i]
                        t = v["tensor"]
                        source = case["inputs"][j]["file"] if "inputs" in case else case["input"]
                        storage = {"float32": "<f4", "int32": "<i8", "int64": "<i8", "bool": "?"}[t["dtype"]]
                        feeds[v["name"]] = np.fromfile(CORPUS / source, dtype=storage).astype(NUMPY_TYPES[t["dtype"]]).reshape(t["shape"])
                    model = target / "model.onnx"
                    answers = run_onnx(model, feeds)
                    self.verify_outputs(path, feeds, answers, ["--weights", str(CORPUS), *flags])
                    imported = target / "reimport.json"
                    imported.write_text(self.cli_run("import", "onnx", model).stdout)
                    self.verify_outputs(imported, feeds, answers, flags)

    def test_import_rejections(self):
        from onnx import helper as h, TensorProto as T
        def make(op, *, dtype=T.FLOAT, opset=18, domain="", shape=(2, 4), **attrs):
            inputs = [h.make_tensor_value_info("X", dtype, list(shape))]
            outputs = [h.make_tensor_value_info("Y", dtype, list(shape))]
            versions = [h.make_opsetid("", opset)]
            if domain:
                versions.append(h.make_opsetid(domain, 1))
            return h.make_model(h.make_graph([h.make_node(op, ["X"], ["Y"], name="bad_node", domain=domain, **attrs)],
                                             "negative", inputs, outputs), ir_version=10, opset_imports=versions)
        gemm = onnx.load(self.corpus / "mlp.onnx")
        next(a for a in gemm.graph.node[0].attribute if a.name == "alpha").f = 2.0
        data_reshape = h.make_model(h.make_graph(
            [h.make_node("Reshape", ["X", "shape"], ["Y"], name="data_reshape")],
            "data_reshape", [h.make_tensor_value_info("X", T.FLOAT, [None, 4]),
                             h.make_tensor_value_info("shape", T.INT64, [2])],
            [h.make_tensor_value_info("Y", T.FLOAT, [None, None])]),
            ir_version=10, opset_imports=[h.make_opsetid("", 18)])
        cases = [("domain", make("Identity", domain="example.custom"), "standard domain"),
                 ("opset", make("Identity", opset=17), "opset 18"),
                 ("dtype", make("Identity", dtype=T.DOUBLE), "tensor type"),
                 ("operator", make("Sigmoid"), "bad_node: unsupported ONNX operation"),
                 ("variant", gemm, "unsupported Gemm variant"),
                 ("data-dependent-shape", data_reshape, "data-dependent runtime shape")]
        for name, model, diagnostic in cases:
            with self.subTest(case=name):
                path = self.root / (name + ".onnx")
                onnx.save(model, path)
                result = self.cli_run("import", "onnx", path, ok=False)
                self.assertEqual(result.stdout, "")
                self.assertIn(diagnostic, result.stderr)

    def test_dynamic_roundtrip(self):
        for name in ("attention", "external", "shape", "unknown"):
            source = self.corpus / (name + ".onnx")
            original = onnx.load(source)
            graph = self.root / (name + ".json")
            graph.write_text(self.cli_run("import", "onnx", source).stdout)
            self.assertEqual(json.loads(graph.read_text())["runtime_version"], 1)
            if name == "attention":
                fixture = ROOT / "crates/g0-ir/tests/fixtures/runtime-attention.json"
                self.assertEqual(json.loads(graph.read_text()), json.loads(fixture.read_text()))
            self.cli_run("check", graph)
            target = self.root / name
            self.cli_run("onnx", graph, "--out", target)
            exported = target / "model.onnx"
            actual = onnx.load(exported)
            self.assertEqual(list(actual.graph.input), list(original.graph.input))
            self.assertEqual(list(actual.graph.output), list(original.graph.output))
            reimported = target / "reimport.json"
            reimported.write_text(self.cli_run("import", "onnx", exported).stdout)
            if name == "attention":
                bad = self.cli_run("check", graph, "--shape", "X=1,3,4",
                                   "--shape", "V=2,3,4", ok=False)
                self.assertIn("conflicting", bad.stderr)
                bad = self.cli_run("check", graph, "--shape", "X=-1,3,4",
                                   "--shape", "V=1,3,4", ok=False)
                self.assertIn("invalid extent", bad.stderr)
            elif name == "shape":
                bad = self.cli_run("check", graph, "--shape", "X=0,3,4", ok=False)
                self.assertIn("ambiguous", bad.stderr)
            for case in sorted(self.corpus.glob(name + "-*.npz")):
                with self.subTest(model=name, case=case.name):
                    with np.load(case) as data:
                        feeds = {v.name: data[v.name] for v in original.graph.input}
                    answers = run_onnx(source, feeds)
                    self.verify_outputs(graph, feeds, answers)
                    self.verify_outputs(reimported, feeds, answers)
                    for a, b in zip(run_onnx(exported, feeds), answers, strict=True):
                        self.assertEqual((a.dtype, a.shape), (b.dtype, b.shape))
                        np.testing.assert_allclose(a, b, atol=1e-5, rtol=1e-5)

    def test_dynamic_dimension_contracts(self):
        from onnx import helper as h, TensorProto as T
        x = h.make_tensor_value_info("X", T.FLOAT, ["B*5", None, 4])
        y = h.make_tensor_value_info("Y", T.FLOAT, ["B*5", None, 4])
        shape = h.make_tensor_value_info("S", T.INT64, [3])
        model = h.make_model(h.make_graph([
            h.make_node("Identity", ["X"], ["Y"]),
            h.make_node("Shape", ["X"], ["S"]),
        ], "opaque", [x], [y, shape]), ir_version=10, opset_imports=[h.make_opsetid("", 18)])
        path = self.root / "opaque.onnx"
        onnx.save(model, path)
        document = self.root / "opaque.json"
        document.write_text(self.cli_run("import", "onnx", path).stdout)
        wire = json.loads(document.read_text())
        self.assertEqual(wire["onnx_symbol_names"], {"d0": "B*5"})
        self.assertEqual(wire["graph"]["values"][0]["tensor"]["shape"], ["d0", None, 4])
        self.assertEqual(wire["anonymous_sources"], {"u0": {"value": 0, "axis": 1}})
        output = self.root / "opaque"
        self.cli_run("onnx", document, "--out", output)
        exported = output / "model.onnx"
        self.assertEqual(list(onnx.load(exported).graph.input), [x])
        for b, s in [(0, 3), (2, 5)]:
            feeds = {"X": np.ones((b, s, 4), dtype=np.float32)}
            answers = run_onnx(path, feeds)
            self.verify_outputs(document, feeds, answers)
            for actual, expected in zip(run_onnx(exported, feeds), answers, strict=True):
                np.testing.assert_array_equal(actual, expected)
        wire["graph"]["values"][0]["tensor"]["shape"][1] = "d0*5"
        wire["anonymous_sources"] = {}
        del wire["dimensions"]["u0"]
        wire["graph"]["values"][-1]["data"]["values"][1] = "d0"
        document.write_text(json.dumps(wire))
        bad = self.cli_run("onnx", document, "--out", self.root / "bad", ok=False)
        self.assertIn("unsupported shape constraint", bad.stderr)

    def test_literal_zero_runtime_reshape(self):
        from onnx import helper as h, TensorProto as T, numpy_helper as nh
        model = h.make_model(h.make_graph([
            h.make_node("Shape", ["X"], ["dims"]),
            h.make_node("Gather", ["dims", "index"], ["batch"], axis=0),
            h.make_node("Concat", ["batch", "zero"], ["target"], axis=0),
            h.make_node("Reshape", ["X", "target"], ["Y"], allowzero=1),
        ], "zero_reshape", [h.make_tensor_value_info("X", T.FLOAT, ["B", 0, 4])],
            [h.make_tensor_value_info("Y", T.FLOAT, ["B", 0])],
            [nh.from_array(np.array([0], np.int64), "index"),
             nh.from_array(np.array([0], np.int64), "zero")]),
            ir_version=10, opset_imports=[h.make_opsetid("", 18)])
        source = self.root / "zero.onnx"
        onnx.save(model, source)
        document = self.root / "zero.json"
        document.write_text(self.cli_run("import", "onnx", source).stdout)
        target = self.root / "zero"
        self.cli_run("onnx", document, "--out", target)
        for b in (1, 3):
            feeds = {"X": np.zeros((b, 0, 4), dtype=np.float32)}
            expected = run_onnx(source, feeds)
            self.assertEqual(expected[0].shape, (b, 0))
            self.verify_outputs(document, feeds, expected)
            np.testing.assert_array_equal(run_onnx(target / "model.onnx", feeds)[0], expected[0])

    def test_export_native_shape_expression(self):
        def value(i, name, shape):
            return {"id": i, "name": name, "producer": i, "data": None,
                    "tensor": {"dtype": "float32", "shape": shape, "layout": None,
                               "quantization": None, "name": name}}
        document = {"runtime_version": 1, "dimensions": {"B": {}}, "graph": {
            "format_version": 4, "opset_version": 5, "name": "native_shape",
            "metadata": {}, "inputs": [0], "outputs": [1],
            "values": [value(0, "X", ["B", 2]), value(1, "Y", [None])],
            "nodes": [
                {"id": 0, "name": "X", "operation": "Input", "inputs": [],
                 "outputs": [0], "attributes": {}, "metadata": {}},
                {"id": 1, "name": "Y", "operation": "Reshape", "inputs": [0],
                 "outputs": [1], "attributes": {"shape": ["B*2"]}, "metadata": {}},
            ]}}
        graph = self.root / "native.json"
        graph.write_text(json.dumps(document))
        target = self.root / "native"
        self.cli_run("onnx", graph, "--out", target)
        exported = target / "model.onnx"
        self.assertIn("Mul", [n.op_type for n in onnx.load(exported).graph.node])
        imported = target / "reimport.json"
        imported.write_text(self.cli_run("import", "onnx", exported).stdout)
        for b in (0, 1, 5):
            inputs = {"X": np.arange(b * 2, dtype=np.float32).reshape(b, 2)}
            expected = [inputs["X"].reshape(-1)]
            self.verify_outputs(graph, inputs, expected)
            self.verify_outputs(imported, inputs, expected)
            np.testing.assert_array_equal(run_onnx(exported, inputs)[0], expected[0])

    def test_scan_custom_rnn(self):
        from onnx import helper as h, numpy_helper as nh
        from scan_example import make_model, reference, info
        model = make_model()
        graph = model.graph
        source = self.root / "rnn.onnx"
        onnx.save(model, source)
        document = self.root / "rnn.json"
        document.write_text(self.cli_run("import", "onnx", source).stdout)
        self.assertEqual(json.loads(document.read_text())["runtime_version"], 2)
        self.assertIn(2, json.loads(self.cli_run("capabilities", "rust").stdout)["g0_ir"]["runtime_versions"])
        self.cli_run("check", document)
        target = self.root / "rnn"
        self.cli_run("onnx", document, "--out", target)
        exported = target / "model.onnx"
        imported = target / "reimport.json"
        imported.write_text(self.cli_run("import", "onnx", exported).stdout)
        self.assertEqual(list(onnx.load(exported).graph.input), list(graph.input))
        self.assertEqual(list(onnx.load(exported).graph.output), list(graph.output))
        rust_expected = []
        for steps in (0, 1, 5):
            initial = np.array([[0.2, -0.3]], np.float32)
            x = np.arange(steps * 2, dtype=np.float32).reshape(steps, 1, 2) / 5
            expected = reference(initial, x)
            rust_expected.extend(expected)
            feeds = {"H0": initial, "X": x}
            self.verify_outputs(document, feeds, expected)
            self.verify_outputs(imported, feeds, expected)
            for path in (source, exported):
                try:
                    actual_outputs = run_onnx(path, feeds)
                except ort.capi.onnxruntime_pybind11_state.Fail as error:
                    # ORT 1.32.0 slices element zero even when Scan has no
                    # elements. The independent recurrence and both G0-IR
                    # executions still check the empty-sequence contract.
                    self.assertEqual(steps, 0)
                    self.assertIn("Invalid dim0_offset", str(error))
                    continue
                for actual, answer in zip(actual_outputs, expected, strict=True):
                    self.assertEqual((actual.dtype, actual.shape), (answer.dtype, answer.shape))
                    np.testing.assert_allclose(actual, answer, rtol=1e-5, atol=1e-5)
        code = self.cli_run("rust", document).stdout
        rust_file = self.root / "scan.rs"
        rust_file.write_text(code + """
fn main() {
    for steps in [0usize, 1, 5] {
        let x: Vec<_> = (0..steps*2).map(|i| i as f32 / 5.0).collect();
        let (carry, out) = run_scan(&[0.2, -0.3], &x, steps, 5).unwrap();
        println!("{:?}", carry);
        println!("{:?}", out);
    }
    assert!(run_scan(&[0.2,-0.3], &[0.0,0.2], 1, 0).is_err());
}
""")
        binary = self.root / "scan-rust"
        sp.run(["rustc", "--edition=2021", "-Awarnings", rust_file, "-o", binary], check=True, capture_output=True)
        actual_lines = sp.check_output([binary], text=True).splitlines()
        for actual, expected in zip(actual_lines, rust_expected, strict=True):
            np.testing.assert_allclose(json.loads(actual), expected.reshape(-1), rtol=1e-5, atol=1e-5)
        legacy = self.root / "g0-ir-legacy"
        legacy.write_text(f"#!{sys.executable}\nimport sys,json\nsys.path.insert(0,{str(Path(__file__).parent)!r})\nfrom export_model import capabilities\np=capabilities();p['g0_ir']['runtime_versions']=[1];print(json.dumps(p))\n")
        legacy.chmod(0o755)
        self.assertIn("does not support Scan", self.cli_run("legacy", document, ok=False).stderr)
        invalid = onnx.load(source)
        invalid.graph.node[0].attribute.extend([h.make_attribute("scan_input_directions", [1])])
        bad = self.root / "bad.onnx"
        onnx.save(invalid, bad)
        self.assertIn("forward axis", self.cli_run("import", "onnx", bad, ok=False).stderr)
        # A legal ONNX lexical capture is intentionally outside this profile.
        captured = onnx.load(source)
        region = next(a.g for a in captured.graph.node[0].attribute if a.name == "body")
        captured.graph.initializer.append(region.initializer[0])
        del region.initializer[0]
        captured_path = self.root / "capture.onnx"
        onnx.save(captured, captured_path)
        self.assertIn("body-owned", self.cli_run("import", "onnx", captured_path, ok=False).stderr)
        nested = onnx.load(source)
        region = next(a.g for a in nested.graph.node[0].attribute if a.name == "body")
        region.initializer.append(nh.from_array(np.array(True), "cond"))
        then = h.make_graph([h.make_node("Identity", ["next"], ["branch"])], "then", [], [info("branch", [1, 2])])
        otherwise = h.make_graph([h.make_node("Identity", ["next"], ["branch"])], "else", [], [info("branch", [1, 2])])
        region.node[-1].CopyFrom(h.make_node("If", ["cond"], ["sample"], then_branch=then, else_branch=otherwise))
        nested_path = self.root / "nested.onnx"
        onnx.save(nested, nested_path)
        self.assertIn("nested Scan regions", self.cli_run("import", "onnx", nested_path, ok=False).stderr)

    def test_nonfinite_relu_semantics(self):
        from onnx import helper as h, TensorProto as T
        model = h.make_model(h.make_graph(
            [h.make_node("Relu", ["X"], ["Y"])], "relu",
            [h.make_tensor_value_info("X", T.FLOAT, [4])],
            [h.make_tensor_value_info("Y", T.FLOAT, [4])]),
            ir_version=10, opset_imports=[h.make_opsetid("", 18)])
        source = self.root / "relu.onnx"
        onnx.save(model, source)
        feeds = {"X": np.array([np.nan, np.inf, -np.inf, -1.0], dtype=np.float32)}
        graph = self.root / "relu.json"
        graph.write_text(self.cli_run("import", "onnx", source).stdout)
        expected = run_onnx(source, feeds)
        self.verify_outputs(graph, feeds, expected)
        target = self.root / "relu"
        self.cli_run("onnx", graph, "--out", target)
        np.testing.assert_allclose(run_onnx(target / "model.onnx", feeds)[0], expected[0],
                                   atol=0, rtol=0, equal_nan=True)
        # A native ReLU intentionally has the existing G0-IR max semantics.
        original = json.loads(graph.read_text())
        original["nodes"] = [original["nodes"][0], {
            "id": 1, "name": "Y", "operation": "ReLU", "inputs": [0],
            "outputs": [1], "attributes": {}, "metadata": {}}]
        result = original["values"][-1]
        result["id"] = result["producer"] = 1
        original["values"] = [original["values"][0], result]
        original["outputs"] = [1]
        graph.write_text(json.dumps(original))
        expected = [np.array([0, np.inf, 0, 0], np.float32)]
        self.verify_outputs(graph, feeds, expected)
        target = self.root / "native_relu"
        self.cli_run("onnx", graph, "--out", target)
        np.testing.assert_array_equal(run_onnx(target / "model.onnx", feeds)[0], expected[0])
        imported = target / "reimport.json"
        imported.write_text(self.cli_run("import", "onnx", target / "model.onnx").stdout)
        self.verify_outputs(imported, feeds, expected)


if __name__ == "__main__":
    unittest.main()
