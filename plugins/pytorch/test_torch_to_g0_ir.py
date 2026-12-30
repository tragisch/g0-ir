#!/usr/bin/env python3
"""Tests for the PyTorch -> G0-IR exporter.

Run from the repository root:

    KMP_DUPLICATE_LIB_OK=TRUE python3 -m unittest discover -s plugins/pytorch

The numeric tests build `g0-ir` with cargo, emit Rust (resolving external
weights through `--weights`), compile it with rustc, and compare its output
with PyTorch. The transformer test also runs the Core AI backend when the
pinned toolchain in `plugins/coreai/.venv` exists. They skip when torch, cargo, or rustc is unavailable, or when
`import torch` cannot run (for example because two libomp copies abort the
interpreter on macOS without KMP_DUPLICATE_LIB_OK=TRUE).
"""

import json
import os
import shutil
import subprocess
import sys
import tempfile
import unittest
import warnings
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(Path(__file__).parent))


def torch_importable() -> bool:
    result = subprocess.run(
        [sys.executable, "-c", "import torch, numpy"],
        capture_output=True,
        env=dict(os.environ),
    )
    return result.returncode == 0


TORCH_OK = torch_importable()
TOOLS_OK = all(shutil.which(tool) for tool in ("cargo", "rustc"))

if TORCH_OK:
    import torch
    import torch.nn as nn
    from torch_to_g0_ir import Converter, DimensionError, GraphBuilder, UnsupportedOperation, export_model


def build_g0_ir_binary() -> Path:
    subprocess.run(
        ["cargo", "build", "--quiet", "--manifest-path", str(ROOT / "Cargo.toml")],
        cwd=ROOT, check=True,
    )
    return ROOT / "target" / "debug" / "g0-ir"


@unittest.skipUnless(TORCH_OK, "torch is not importable in this interpreter")
class ExporterTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.g0_ir = build_g0_ir_binary() if TOOLS_OK else None

    def setUp(self):
        self.directory = Path(tempfile.mkdtemp(prefix="g0_ir_export_"))
        self.addCleanup(shutil.rmtree, self.directory, ignore_errors=True)

    def test_nonfinite_constants_are_rejected(self):
        builder = GraphBuilder(torch)
        for value in (float("inf"), float("-inf"), float("nan")):
            with self.assertRaisesRegex(UnsupportedOperation, "non-finite"):
                builder.constant("bad", torch.tensor([value]))

    def test_default_parameter_uses_requested_dtype(self):
        converter = Converter.__new__(Converter)
        converter.torch = torch
        converter.builder = GraphBuilder(torch)
        node = type("Node", (), {"name": "norm"})()
        for dtype in ("float16", "float64"):
            value = converter.parameter(node, None, 2, 1.0, dtype)
            self.assertEqual(converter.builder.constants[value].dtype, getattr(torch, dtype))

    def test_layer_norm_default_scale_uses_requested_dtype(self):
        for dtype in ("float16", "float64"):
            converter = Converter.__new__(Converter)
            converter.torch = torch
            converter.builder = GraphBuilder(torch)
            converter.meta = lambda node: ([2], dtype)
            converter.emit = lambda *args: 0
            converter.tuples = {}
            source, bias = object(), object()
            converter.values = {source: 0, bias: 1}
            node = type("Node", (), {})()
            node.name = "norm"
            node.args = (source, [2], None, bias)
            node.kwargs = {}
            converter.layer_norm(node)
            tensor = next(iter(converter.builder.constants.values()))
            self.assertEqual(tensor.dtype, getattr(torch, dtype))

    def export(self, model, inputs, name="model", **kwargs):
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            return export_model(
                model.eval(), inputs, graph_name=name,
                output_path=self.directory / f"{name}.g0-ir.json", **kwargs,
            )

    def g0_ir_check(self, name):
        if self.g0_ir is None:
            return
        result = subprocess.run(
            [str(self.g0_ir), "check", str(self.directory / f"{name}.g0-ir.json")],
            capture_output=True, text=True,
        )
        self.assertEqual(result.returncode, 0, result.stderr)

    def assert_matches_torch(self, model, inputs, name, atol=1e-4, rtol=1e-4, **kwargs):
        """Exports `model`, runs the emitted Rust, and compares with torch."""
        self.export(model, inputs, name, **kwargs)
        self.g0_ir_check(name)
        if self.g0_ir is None:
            self.skipTest("cargo/rustc unavailable")
        json_path = self.directory / f"{name}.g0-ir.json"
        emitted = subprocess.run(
            [str(self.g0_ir), "rust", str(json_path), "--weights", str(self.directory)],
            capture_output=True, text=True,
        )
        self.assertEqual(emitted.returncode, 0, emitted.stderr)
        arguments = ", ".join(
            "&" + json.dumps(x.flatten().tolist()) for x in inputs
        )
        source = self.directory / f"{name}.rs"
        source.write_text(
            emitted.stdout
            + f"\nfn main() {{ println!(\"{{:?}}\", run_{name}({arguments})); }}\n"
        )
        binary = self.directory / name
        compiled = subprocess.run(
            ["rustc", "--edition=2021", "-O", str(source), "-o", str(binary)], cwd=ROOT,
            capture_output=True, text=True,
        )
        self.assertEqual(compiled.returncode, 0, compiled.stderr)
        ran = subprocess.run([str(binary)], capture_output=True, text=True)
        self.assertEqual(ran.returncode, 0, ran.stderr)
        with torch.no_grad():
            expected = model(*inputs).flatten()
        actual = torch.tensor(json.loads(ran.stdout), dtype=expected.dtype)
        self.assertEqual(actual.shape, expected.shape)
        self.assertTrue(
            torch.allclose(actual, expected, atol=atol, rtol=rtol),
            f"max diff {(actual - expected).abs().max().item()}",
        )

    def assert_core_ai_matches_torch(self, model, inputs, name, atol=1e-4):
        """Runs the exported graph through Core AI when its pinned toolchain
        (`plugins/coreai/.venv`, macOS 27) is available."""
        python = ROOT / "tools" / "coreai" / ".venv" / "bin" / "python"
        if self.g0_ir is None or not python.exists():
            return
        json_path = self.directory / f"{name}.g0-ir.json"
        script = self.directory / f"{name}_coreai.py"
        emitted = subprocess.run(
            [str(self.g0_ir), "coreai", str(json_path), "--weights", str(self.directory)],
            capture_output=True, text=True,
        )
        self.assertEqual(emitted.returncode, 0, emitted.stderr)
        script.write_text(emitted.stdout)
        model_path = self.directory / f"{name}.aimodel"
        built = subprocess.run([str(python), str(script), str(model_path)],
                               capture_output=True, text=True)
        self.assertEqual(built.returncode, 0, built.stderr[-2000:])
        graph = json.loads(json_path.read_text())
        request = {}
        for value_id, tensor in zip(graph["inputs"], inputs):
            value = graph["values"][value_id]
            request[value["name"]] = {
                "shape": value["tensor"]["shape"],
                "dtype": value["tensor"]["dtype"],
                "data": tensor.flatten().tolist(),
            }
        request_path = self.directory / f"{name}_inputs.json"
        request_path.write_text(json.dumps(request))
        ran = subprocess.run(
            [str(python), str(ROOT / "tools" / "coreai" / "run_graph.py"), str(model_path),
             name, str(request_path)],
            capture_output=True, text=True,
        )
        self.assertEqual(ran.returncode, 0, ran.stderr[-2000:])
        actual = torch.tensor(json.loads(ran.stdout))
        with torch.no_grad():
            expected = model(*inputs).flatten()
        self.assertTrue(
            torch.allclose(actual, expected, atol=atol, rtol=1e-4),
            f"Core AI max diff {(actual - expected).abs().max().item()}",
        )

    def test_mlp_uses_v4_inline_weights_and_opset1(self):
        torch.manual_seed(0)
        model = nn.Sequential(nn.Linear(4, 3), nn.ReLU(), nn.Linear(3, 2), nn.Softmax(dim=-1))
        ir = self.export(model, (torch.randn(1, 4),), "mlp")
        self.assertEqual(ir["format_version"], 4)
        self.assertEqual(ir["opset_version"], 1)
        kinds = {v["data"]["kind"] for v in ir["values"] if v["data"]}
        self.assertEqual(kinds, {"inline"})
        self.g0_ir_check("mlp")
        self.assert_matches_torch(model, (torch.randn(1, 4),), "mlp")

    def test_large_weights_move_to_a_girw_package(self):
        torch.manual_seed(1)
        model = nn.Sequential(nn.Linear(64, 96), nn.Tanh(), nn.Linear(96, 4))
        inputs = (torch.randn(2, 64),)
        ir = self.export(model, inputs, "large", weights_path=self.directory / "large.girw")
        external = [v for v in ir["values"] if (v["data"] or {}).get("kind") == "external"]
        inline = [v for v in ir["values"] if (v["data"] or {}).get("kind") == "inline"]
        self.assertEqual(len(external), 1)  # only the 64x96 matrix reaches 4096 elements
        self.assertEqual(len(inline), 3)  # both biases and the 96x4 matrix stay inline
        self.assertTrue((self.directory / "large.girw").exists())
        self.assertTrue(all(v["data"]["package"] == "large.girw" for v in external))
        self.assert_matches_torch(
            model, inputs, "large", weights_path=self.directory / "large.girw"
        )

    def test_opset2_elementwise_reduction_and_shape_operations(self):
        class Net(nn.Module):
            def forward(self, x):
                y = torch.cat([x * 2.0 - 1.0, x / 3.0 + 0.5], dim=1)
                y = nn.functional.silu(y)
                y = y.unsqueeze(1).expand(-1, 2, -1)[:, :, 1:]
                y = torch.sqrt(torch.exp(-y))
                return y.mean(dim=-1) + y.amax(dim=(1, 2), keepdim=True).squeeze(-1)

        torch.manual_seed(2)
        model = Net()
        inputs = (torch.randn(2, 3),)
        ir = self.export(model, inputs, "ops2")
        self.assertEqual(ir["opset_version"], 2)
        self.assert_matches_torch(model, inputs, "ops2")

    def test_cnn_with_batch_norm_and_pooling(self):
        torch.manual_seed(3)
        model = nn.Sequential(
            nn.Conv2d(2, 4, 3, padding=1), nn.BatchNorm2d(4), nn.ReLU(),
            nn.MaxPool2d(2), nn.Conv2d(4, 4, 3, stride=2, groups=2, bias=False),
            nn.AvgPool2d(1), nn.Flatten(), nn.Linear(4, 3),
        )
        for module in model.modules():
            if isinstance(module, nn.BatchNorm2d):
                module.running_mean.normal_()
                module.running_var.uniform_(0.5, 1.5)
        inputs = (torch.randn(1, 2, 8, 8),)
        ir = self.export(model, inputs, "cnn")
        self.assertEqual(ir["opset_version"], 2)
        self.assert_matches_torch(model, inputs, "cnn")

    def test_layer_norm_and_batched_matmul(self):
        class Net(nn.Module):
            def __init__(self):
                super().__init__()
                self.norm = nn.LayerNorm(4)
                self.proj = nn.Linear(4, 4)

            def forward(self, x):
                y = self.norm(x)
                return torch.softmax(torch.bmm(self.proj(y), y.transpose(1, 2)), dim=1)

        torch.manual_seed(4)
        model = Net()
        inputs = (torch.randn(2, 3, 4),)
        ir = self.export(model, inputs, "attention")
        self.assertEqual(ir["opset_version"], 2)
        self.assert_matches_torch(model, inputs, "attention")

    def test_small_transformer_with_embeddings_and_masks(self):
        import math

        class Block(nn.Module):
            def __init__(self, vocab=11, dim=8, heads=2, seq=5):
                super().__init__()
                self.embed = nn.Embedding(vocab, dim)
                self.pos = nn.Embedding(seq, dim)
                self.norm1 = nn.LayerNorm(dim)
                self.qkv = nn.Linear(dim, 3 * dim)
                self.proj = nn.Linear(dim, dim)
                self.norm2 = nn.LayerNorm(dim)
                self.ff = nn.Sequential(
                    nn.Linear(dim, 4 * dim), nn.GELU(), nn.Linear(4 * dim, dim)
                )
                self.head = nn.Linear(dim, vocab)
                self.heads, self.dim = heads, dim

            def forward(self, ids, padding):
                b, t = ids.shape
                x = self.embed(ids) + self.pos(torch.arange(t))
                h = self.norm1(x)
                q, k, v = self.qkv(h).split(self.dim, dim=-1)
                q = q.view(b, t, self.heads, -1).transpose(1, 2)
                k = k.view(b, t, self.heads, -1).transpose(1, 2)
                v = v.view(b, t, self.heads, -1).transpose(1, 2)
                scores = q @ k.transpose(-2, -1) / math.sqrt(self.dim // self.heads)
                causal = torch.ones(t, t, dtype=torch.bool).tril()
                keep = causal & (padding == 0)[:, None, None, :]
                scores = scores.masked_fill(~keep, -1e9)
                attended = torch.softmax(scores, dim=-1) @ v
                x = x + self.proj(attended.transpose(1, 2).reshape(b, t, self.dim))
                x = x + self.ff(self.norm2(x))
                return torch.log_softmax(self.head(x), dim=-1)

        torch.manual_seed(5)
        model = Block()
        inputs = (
            torch.tensor([[1, 4, 2, 9, 0], [3, 3, 7, 1, 5]]),
            torch.tensor([[0, 0, 0, 1, 1], [0, 0, 0, 0, 0]]),
        )
        ir = self.export(model, inputs, "transformer")
        self.assertEqual(ir["opset_version"], 3)
        operations = {node["operation"] for node in ir["nodes"]}
        self.assertTrue({"Gather", "Where", "Equal", "And", "Not", "Range"} <= operations)
        self.assert_matches_torch(model, inputs, "transformer")
        self.assert_core_ai_matches_torch(model, inputs, "transformer")

    def test_torch_transformer_encoder_layer_with_padding_mask(self):
        class Encoder(nn.Module):
            def __init__(self):
                super().__init__()
                layer = nn.TransformerEncoderLayer(
                    8, 2, 16, dropout=0.0, activation="gelu",
                    batch_first=True, norm_first=True,
                )
                self.encoder = nn.TransformerEncoder(
                    layer, 2, enable_nested_tensor=False
                )

            def forward(self, x, padding):
                return self.encoder(x, src_key_padding_mask=padding)

        torch.manual_seed(7)
        model = Encoder()
        padding = torch.tensor([[False] * 5, [False] * 3 + [True] * 2])
        inputs = (torch.randn(2, 5, 8), padding)
        self.assert_matches_torch(model, inputs, "encoder")
        # Compare with the decomposed attention path, which zeros fully masked
        # rows. The native eager fast path can instead return NaNs.
        fastpath = torch.backends.mha.get_fastpath_enabled()
        try:
            torch.backends.mha.set_fastpath_enabled(False)
            self.assert_matches_torch(model, (inputs[0], torch.ones_like(padding)), "encoder_all_masked")
        finally:
            torch.backends.mha.set_fastpath_enabled(fastpath)

    def test_opset5_elementwise_clip_and_argmax(self):
        class Net(nn.Module):
            def forward(self, x):
                y = torch.abs(x) ** 1.5 + torch.sin(x) * torch.cos(x)
                y = torch.minimum(y, x + 1.0) + torch.maximum(x, torch.pow(x.abs(), x))
                y = torch.clamp(y, min=-1.0, max=2.0) + x.clamp_min(0.0)
                index = torch.argmax(x, dim=1).to(torch.float32)
                return y.amin(dim=-1) + index

        torch.manual_seed(5)
        model = Net()
        inputs = (torch.randn(2, 4),)
        ir = self.export(model, inputs, "ops5")
        self.assertEqual(ir["opset_version"], 5)
        operations = {node["operation"] for node in ir["nodes"]}
        for operation in ("Abs", "Sin", "Cos", "Pow", "Min", "Max", "Clip",
                          "ReduceMin", "ArgMax"):
            self.assertIn(operation, operations)
        self.assert_matches_torch(model, inputs, "ops5")

    def test_float64_model_exports_and_runs_in_double_precision(self):
        torch.manual_seed(6)
        model = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.LayerNorm(16),
                              nn.Linear(16, 3)).double()
        inputs = (torch.randn(2, 8, dtype=torch.float64),)
        ir = self.export(model, inputs, "f64")
        storages = {(v["data"] or {}).get("storage_dtype") for v in ir["values"]}
        self.assertIn("float64", storages)
        self.assertNotIn("float32", storages)
        dtypes = {v["tensor"]["dtype"] for v in ir["values"]}
        self.assertEqual(dtypes, {"float64"})
        self.assert_matches_torch(model, inputs, "f64", atol=1e-12, rtol=1e-12)

    def test_float64_weights_move_to_a_girw_package(self):
        torch.manual_seed(7)
        model = nn.Sequential(nn.Linear(64, 96), nn.Tanh(), nn.Linear(96, 4)).double()
        inputs = (torch.randn(2, 64, dtype=torch.float64),)
        ir = self.export(model, inputs, "large64", weights_path=self.directory / "large64.girw")
        external = [v for v in ir["values"] if (v["data"] or {}).get("kind") == "external"]
        self.assertEqual(len(external), 1)
        self.assertEqual(external[0]["data"]["storage_dtype"], "float64")
        self.assertEqual(external[0]["data"]["byte_length"], 64 * 96 * 8)
        self.assert_matches_torch(
            model, inputs, "large64", atol=1e-12, rtol=1e-12,
            weights_path=self.directory / "large64.girw",
        )

    def test_unsupported_operation_is_reported(self):
        class Net(nn.Module):
            def forward(self, x):
                return torch.cumsum(x, dim=0)

        with self.assertRaises(NotImplementedError):
            self.export(Net(), (torch.randn(2),), "unsupported")

    def assert_template_matches_torch(self, model, name, make_inputs, bindings, atol=1e-4):
        """Specializes the exported template `name` with each binding (`--dim`),
        runs the emitted Rust, and compares with torch on matching inputs."""
        if self.g0_ir is None:
            self.skipTest("cargo/rustc unavailable")
        json_path = self.directory / f"{name}.g0-ir.json"
        for binding in bindings:
            dims = [arg for key, size in binding.items() for arg in ("--dim", f"{key}={size}")]
            checked = subprocess.run(
                [str(self.g0_ir), "check", str(json_path), *dims],
                capture_output=True, text=True,
            )
            self.assertEqual(checked.returncode, 0, checked.stderr)
            emitted = subprocess.run(
                [str(self.g0_ir), "rust", str(json_path), "--weights", str(self.directory), *dims],
                capture_output=True, text=True,
            )
            self.assertEqual(emitted.returncode, 0, emitted.stderr)
            inputs = make_inputs(**binding)
            arguments = ", ".join("&" + json.dumps(x.flatten().tolist()) for x in inputs)
            tag = "_".join(f"{key}{size}" for key, size in binding.items())
            source = self.directory / f"{name}_{tag}.rs"
            source.write_text(
                emitted.stdout
                + f"\nfn main() {{ println!(\"{{:?}}\", run_{name}({arguments})); }}\n"
            )
            binary = self.directory / f"{name}_{tag}"
            compiled = subprocess.run(
                ["rustc", "--edition=2021", "-O", str(source), "-o", str(binary)], cwd=ROOT,
                capture_output=True, text=True,
            )
            self.assertEqual(compiled.returncode, 0, compiled.stderr)
            ran = subprocess.run([str(binary)], capture_output=True, text=True)
            self.assertEqual(ran.returncode, 0, ran.stderr)
            with torch.no_grad():
                expected = model(*inputs).flatten()
            actual = torch.tensor(json.loads(ran.stdout), dtype=expected.dtype)
            self.assertEqual(actual.shape, expected.shape, binding)
            self.assertTrue(
                torch.allclose(actual, expected, atol=atol, rtol=1e-4),
                f"{binding}: max diff {(actual - expected).abs().max().item()}",
            )

    def test_dynamic_batch_exports_a_template(self):
        torch.manual_seed(3)
        model = nn.Sequential(nn.Linear(6, 5), nn.ReLU(), nn.Linear(5, 3), nn.Softmax(dim=-1))
        ir = self.export(model, (torch.randn(2, 6),), "dynbatch", dynamic_dims={"B": [(0, 0)]})
        self.assertEqual(ir["dimensions"], ["B"])
        shapes = {tuple(ir["values"][i]["tensor"]["shape"]) for i in ir["inputs"] + ir["outputs"]}
        self.assertEqual(shapes, {("B", 6), ("B", 3)})
        if self.g0_ir is not None:
            unbound = subprocess.run(
                [str(self.g0_ir), "check", str(self.directory / "dynbatch.g0-ir.json")],
                capture_output=True, text=True,
            )
            self.assertNotEqual(unbound.returncode, 0)
            self.assertIn("`B`", unbound.stderr)
        self.assert_template_matches_torch(
            model, "dynbatch", lambda B: (torch.randn(B, 6),), [{"B": 1}, {"B": 4}],
        )

    def test_dynamic_batch_transformer_binds_reshape_targets(self):
        import math

        class Attention(nn.Module):
            def __init__(self, vocab=11, dim=8, heads=2, seq=5):
                super().__init__()
                self.embed = nn.Embedding(vocab, dim)
                self.qkv = nn.Linear(dim, 3 * dim)
                self.proj = nn.Linear(dim, vocab)
                self.heads, self.dim = heads, dim

            def forward(self, ids):
                b, t = ids.shape
                x = self.embed(ids)
                q, k, v = self.qkv(x).split(self.dim, dim=-1)
                q = q.view(b, t, self.heads, -1).transpose(1, 2)
                k = k.view(b, t, self.heads, -1).transpose(1, 2)
                v = v.view(b, t, self.heads, -1).transpose(1, 2)
                scores = q @ k.transpose(-2, -1) / math.sqrt(self.dim // self.heads)
                attended = torch.softmax(scores, dim=-1) @ v
                return self.proj(attended.transpose(1, 2).reshape(b, t, self.dim))

        torch.manual_seed(7)
        model = Attention()
        ir = self.export(
            model, (torch.tensor([[1, 4, 2, 9, 0]]),), "dynattn", dynamic_dims={"B": [(0, 0)]},
        )
        reshapes = [n for n in ir["nodes"] if n["operation"] == "Reshape"]
        self.assertTrue(any("B" in n["attributes"].get("shape", []) for n in reshapes), reshapes)
        self.assert_template_matches_torch(
            model, "dynattn", lambda B: (torch.randint(0, 11, (B, 5)),), [{"B": 2}, {"B": 3}],
        )

    def test_derived_sizes_become_dimension_expressions(self):
        class Flatten(nn.Module):
            def forward(self, x):
                return torch.cat([x.reshape(x.shape[0] * 4), torch.ones(1)]) * 2.0

        model = Flatten()
        ir = self.export(model, (torch.randn(3, 4),), "flat", dynamic_dims={"N": [(0, 0)]})
        output = ir["values"][ir["outputs"][0]]["tensor"]["shape"]
        self.assertEqual(output, ["N*4+1"])
        self.assert_template_matches_torch(
            model, "flat", lambda N: (torch.randn(N, 4),), [{"N": 2}, {"N": 6}],
        )

    def test_expand_to_the_input_shape_is_left_out(self):
        class Heads(nn.Module):
            def forward(self, q, k, x):
                # torch.export lowers the 4D matmul to expand, view and bmm;
                # its expands keep the shape. The last one broadcasts.
                return torch.matmul(q, k) + x.expand(q.shape[0], 3, 5, 5)

        model = Heads()
        inputs = (torch.randn(2, 3, 5, 4), torch.randn(2, 3, 4, 5), torch.randn(1, 3, 5, 5))
        ir = self.export(model, inputs, "heads")
        expands = [n for n in ir["nodes"] if n["operation"] == "Expand"]
        self.assertEqual(len(expands), 1, expands)
        source = ir["values"][expands[0]["inputs"][0]]["tensor"]["shape"]
        self.assertEqual((source, expands[0]["attributes"]["shape"]), ([1, 3, 5, 5], [2, 3, 5, 5]))
        self.assert_matches_torch(model, inputs, "heads")
        template = self.export(
            model, (inputs[0], inputs[1], inputs[2]), "heads_dynamic",
            dynamic_dims={"B": [(0, 0), (1, 0)]},
        )
        expands = [n for n in template["nodes"] if n["operation"] == "Expand"]
        self.assertEqual([n["attributes"]["shape"] for n in expands], [["B", 3, 5, 5]])

    def test_unsupported_dimension_dependencies_are_rejected(self):
        class Gram(nn.Module):
            def forward(self, x):
                return (x @ x.T).reshape(-1)

        with self.assertRaisesRegex(DimensionError, "not a dimension expression"):
            self.export(Gram(), (torch.randn(3, 4),), "gram", dynamic_dims={"N": [(0, 0)]})

if __name__ == "__main__":
    unittest.main()
