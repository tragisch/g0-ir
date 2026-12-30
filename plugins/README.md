# G0-IR Plugins (`plugins/`)

All framework frontends and target-product backends live outside G0-IR Core as standalone plugins:

```text
Frontend Plugin (g0-ir-import-<name>)
    │  G0-IR JSON v4 + .girw weights
    ▼
G0-IR Core (validate -> optimize -> capability check)
    │  Canonical G0-IR JSON / ExecutionPlan
    ▼
Backend Plugin (g0-ir-<name>)
```

## Included Plugins

| Directory | Binaries / Modules | Role |
| :--- | :--- | :--- |
| [`plugins/coreai/`](coreai/README.md) | `g0-ir-coreai` | Backend: emits Core AI Python authoring code (`AIProgram` / `.aimodel`) |
| [`plugins/pytorch/`](pytorch/README.md) | `g0-ir-import-pytorch`, `g0-ir-pytorch` | Frontend (`torch.export` $\rightarrow$ G0-IR) & Backend (G0-IR $\rightarrow$ `torch.nn.Module`) |
| [`plugins/tensorflow/`](tensorflow/README.md) | `g0-ir-import-tensorflow`, `g0-ir-tensorflow` | Frontend (SavedModel or Python → G0-IR) and backend (G0-IR → `tf.Module`) |
| [`plugins/onnx/`](onnx/README.md) | `g0-ir-import-onnx`, `g0-ir-onnx` | ONNX import/export using the official ONNX package, with static, runtime-shape and bounded Scan profiles |
| [`plugins/nm_lib/`](nm_lib/README.md) | `g0-ir-nm_lib`, `g0_ir_nm_lib::session` | Backend & C-API FFI session adapter for `nm_lib` |
| [`plugins/cubecl/`](cubecl/README.md) | `g0-ir-cubecl`, `g0-ir-cubecl-run` | Optional FP32 Metal backend and persistent inference session on Apple Silicon |
| [`plugins/burn/`](burn/README.md) | `g0_ir_burn` (Rust library) | Frontend: captures a static Burn model as a G0-IR graph with module-path parameter names |

---

## Unified Plugin Architecture

G0-IR discovers plugins next to the `g0-ir` binary or on `PATH` and sets `G0_IR_PLUGIN_PROTOCOL=1`.

### 1. Frontend Plugins (`g0-ir-import-<name>`)

See the [frontend protocol](../docs/specifications/plugin-protocol.md).

**Minimal Frontend Plugin (`g0-ir-import-custom`):**
```python
#!/usr/bin/env python3
import json, sys

graph = {
    "format_version": 4,
    "opset_version": 1,
    "name": "relu_example",
    "metadata": {},
    "inputs": [0],
    "outputs": [1],
    "values": [
        {"id": 0, "name": "x", "producer": 0, "tensor": {"dtype": "float32", "shape": [1, 4], "layout": None, "quantization": None, "name": "x"}, "data": None},
        {"id": 1, "name": "y", "producer": 1, "tensor": {"dtype": "float32", "shape": [1, 4], "layout": None, "quantization": None, "name": "y"}, "data": None},
    ],
    "nodes": [
        {"id": 0, "name": "x", "operation": "Input", "inputs": [], "outputs": [0], "attributes": {}, "metadata": {}},
        {"id": 1, "name": "relu", "operation": "ReLU", "inputs": [0], "outputs": [1], "attributes": {}, "metadata": {}},
    ],
}
json.dump(graph, sys.stdout)
```

Save this as `g0-ir-import-custom`, make it executable (`chmod +x g0-ir-import-custom`),
and add its directory to `PATH`. Then run `g0-ir import custom > custom.g0-ir.json`
and `g0-ir check custom.g0-ir.json`; the second command prints `ok`.

---

### 2. Backend Plugins (`g0-ir-<name>`)

See the [backend protocol](../docs/specifications/plugin-protocol.md).

#### Option A: Writing a Backend Plugin in Rust

Implement [`g0_ir::Backend`](../crates/g0-ir/src/backends/mod.rs) and call [`g0_ir::plugin::serve`](../crates/g0-ir/src/plugin.rs) in `main.rs`. `serve` handles `--capabilities`, argument parsing, stdin deserialization, and `--out` file delivery automatically.

Create a package under `plugins/mybackend` in the repository. The empty
`[workspace]` section makes it a standalone Cargo project for this guide.

**`Cargo.toml`:**
```toml
[package]
name = "g0-ir-mybackend"
version = "0.1.0"
edition = "2021"

[[bin]]
name = "g0-ir-mybackend"
path = "src/main.rs"

[dependencies]
g0-ir = { path = "../../crates/g0-ir" }

[workspace]
```

**`src/main.rs`:**
```rust
use g0_ir::backends::{reject_args, KNOWN_OPSET_VERSIONS};
use g0_ir::{Backend, BackendError, BackendOutput, Capabilities, DType, EmitOptions, Graph, Operation};

pub struct MyBackend;

impl Backend for MyBackend {
    fn name(&self) -> &str { "mybackend" }
    fn description(&self) -> &str { "emit custom target code" }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new("mybackend")
            .with_opset_versions(KNOWN_OPSET_VERSIONS)
            .with_operations([Operation::Input, Operation::Constant, Operation::MatMul, Operation::ReLU])
            .with_dtypes([DType::Float32])
            .with_multiple_outputs(true)
    }

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        reject_args("mybackend", options)?;
        let plan = if options.no_optimize {
            g0_ir::prepare_unoptimized(graph, &self.capabilities())?
        } else {
            g0_ir::prepare(graph, &self.capabilities())?
        };
        Ok(BackendOutput::Text(format!("// {} nodes\n", plan.execution_order().len())))
    }
}

fn main() {
    std::process::exit(g0_ir::plugin::serve(&MyBackend));
}
```

From the repository root, build and expose the executable:

```sh
cargo build --manifest-path plugins/mybackend/Cargo.toml
export PATH="$PWD/plugins/mybackend/target/debug:$PATH"
g0-ir capabilities mybackend
```

Using the graph from the [quickstart](../docs/guides/quickstart.md), run
`g0-ir mybackend first.g0-ir.json` and repeat with `--no-optimize`.
Both print `// 2 nodes` for this graph. The backend checks its capabilities
and reports the number of nodes in the selected execution plan.

#### Option B: Writing a Backend Plugin in Python / Any Language

Implement `--capabilities` and stdin reading directly. This small text-only
example prints operation names and performs no additional optimization:

```python
#!/usr/bin/env python3
import json, sys

PROFILE = {
    "profile_version": 1,
    "backend": "opcount",
    "g0_ir": {"format_versions": [4], "opset_versions": [1, 2, 3, 4]},
    "dtypes": ["float32"],
    "supports_quantization": False,
    "supports_external_weights": False,
    "requires_constant_data": False,
    "supports_multiple_outputs": True,
    "operations": [{"name": op} for op in ["Input", "Constant", "MatMul", "Add", "ReLU"]],
}

if sys.argv[1:] == ["--capabilities"]:
    json.dump(PROFILE, sys.stdout)
else:
    graph = json.load(sys.stdin)
    for node in graph["nodes"]:
        print(node["operation"])
```

Save this as `g0-ir-opcount`, make it executable and add its directory to
`PATH`. Run `g0-ir capabilities opcount` and `g0-ir opcount first.g0-ir.json`.
The latter prints `Input` and `ReLU` on separate lines. For file-producing
plugins, implement the protocol’s output options and failure handling.

---

## PyTorch and TensorFlow conversion tests

Run the [cross-framework suite](../tools/testing/conformance/cross_framework/test_conversions.py) from the
repository root with Cargo and uv installed. CI runs the same suite on macOS.

```sh
uv sync --locked --project plugins/pytorch --python 3.14
uv sync --locked --project plugins/tensorflow --python 3.12
plugins/tensorflow/.venv/bin/python -m unittest discover -s tools/testing/conformance/cross_framework -v
```

The explicit Bazel target uses the same local environments:

```sh
bazel test //tools/testing/conformance/cross_framework:cross_framework_test \
  --test_env=G0_IR_BACKEND_ROOT="$PWD" --test_env=G0_IR_REQUIRE_BACKENDS=1
```

See the [conversion contract](../docs/specifications/conformance.md#pytorch-and-tensorflow-conversion-tests).

## Conformance Corpus

Every backend plugin runs G0-IR's conformance corpus (`crates/g0-ir/tests/fixtures/conformance`) against its capability profile in its `tests/`, with the helper `g0_ir::conformance`: each case is accepted or rejected with a capability error, the plugin pins its split, and a plugin that can run graphs meets the expected outputs within the manifest's tolerances. See the [conformance contract](../docs/specifications/conformance.md#conformance-corpus) and [test helper example](../docs/guides/backends.md#test-helper-g0_irconformance).
