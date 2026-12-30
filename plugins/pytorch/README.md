# PyTorch Plugin (`plugins/pytorch/`)

Provides both directions between PyTorch 2.x and G0-IR:
- **Frontend (`g0-ir-import-pytorch` / `export.py`):** Exports `torch.nn.Module` via `torch.export` (ATen dialect) to G0-IR JSON v4 + `.girw` weight packages.
- **Backend (`g0-ir-pytorch`):** Emits a trainable `torch.nn.Module` from a G0-IR graph.

---

## 1. Frontend: PyTorch $\rightarrow$ G0-IR

### Supported ATen Operations
- **Opset 1:** `addmm`, `mm`, `add`, `relu`, `sigmoid`, `tanh`, `softmax`, `permute`/`t`/`transpose`, `view`/`reshape`.
- **Opset 2:** `sub`, `mul`, `div`, `neg`, `exp`, `sqrt`, `rsqrt`, `pow` (scalar 2 or 0.5), `silu`, `gelu` (`none` or `tanh`), `mean`/`sum`/`amax`, `bmm`/`matmul`, `cat`, `slice`, `select`, `squeeze`/`unsqueeze`, `expand`, `constant_pad_nd`, 2D `convolution`, `max_pool2d`, `avg_pool2d`, `adaptive_avg_pool2d` (1x1), `batch_norm`, `layer_norm`.
- **Opset 3:** `embedding` (`Gather`), `eq`/`lt`/`le`/`gt`/`ge`, `logical_*`/`bitwise_*` (bool), `to`/`_to_copy` (`Cast`), `arange` (`Range`), `full`/`full_like`/`scalar_tensor`, `where`, `erf`, `log`, `_log_softmax`, `split_with_sizes`, `any`.
- **Opset 5:** `abs`, `sin`, `cos`, `pow` (other exponents and tensor exponents), `minimum`, `maximum`, `clamp`/`clamp_min`/`clamp_max` (scalar bounds, `Clip`), `amin` (`ReduceMin`), `argmax` with `dim`.
- **Weights:** Float tensors $\ge 4096$ elements and 16-bit tensors are stored in `.girw` packages (`--inline-weights` keeps FP32 and FP64 inline). `float64` models (`model.double()`) export with `float64` constants and weights.

### CLI Usage

The G0-IR CLI expects the frontend to print JSON to stdout. Redirect the
CLI output to the graph file and use `--weights` to choose a separate package
location, or `--inline-weights` for small FP32 models.

```bash
uv sync --locked --project plugins/pytorch --python 3.14
export PATH="$PWD/plugins/pytorch:$PATH"

# Built-in models (tinymodel, simple_mlp)
uv run --project plugins/pytorch --locked g0-ir import pytorch --builtin tinymodel --inline-weights > /tmp/tinymodel.g0-ir.json

# Custom model script (must define `model` and `example_inputs`)
uv run --project plugins/pytorch --locked g0-ir import pytorch --model-script examples/pytorch_tinymodel/tiny_model.py --weights /tmp/tiny.girw > /tmp/tiny.g0-ir.json
```

### Dynamic dimensions (templates)

`--dynamic-dim NAME=INPUT:AXIS[,INPUT:AXIS...]` (or `DYNAMIC_DIMS = {"N": [(0, 0)]}`
in a model script, or `export_model(..., dynamic_dims=...)`) writes a template
whose shapes name the dimension:

```bash
uv run --project plugins/pytorch --locked g0-ir import pytorch --model-script model.py --dynamic-dim B=0:0 --inline-weights > model.g0-ir.json
g0-ir rust model.g0-ir.json --dim B=8 > model.rs
```

The model is exported three times with the axis resized to sample sizes
(`dimension_sizes`, default distinct primes such as 5, 7 and 11), and the
graphs are compared: every number that changes must be
`c * (product of dimensions) + d`, such as `B` or `B*5` after a `Linear` on a
3D input flattens it, and becomes that expression. A dependency the template
cannot express (for example `N*N`, a scalar attribute, a node structure or
weights that change with the size) raises `DimensionError`. Models that only
trace for some sizes (positional tables, fixed `view` targets) need fitting
`dimension_sizes`.

`expand` to the input's own shape, which `torch.export` writes when it lowers a
batched `matmul`, is left out of the graph.

A template also runs dynamically: `RuntimeGraph::from_template` in the Rust
core converts it once into a runtime version 1 model for a `RuntimeSession`.

### Python API

```python
from plugins.pytorch.torch_to_g0_ir import export_model

ir_dict = export_model(
    model=model.eval(),
    example_inputs=example_inputs,
    graph_name="my_model",
    output_path="my_model.g0-ir.json",
    weights_path="my_model.girw",
)
```

---

## 2. Backend: G0-IR $\rightarrow$ PyTorch (`g0-ir-pytorch`)

The backend rejects stateful graphs and quantized weights. It emits a standalone Python module defining `Model(nn.Module)`. Weight constants become `nn.Parameter`s; masks, scales, and running statistics become buffers. External `.girw` weights are loaded by offset from `WEIGHTS_DIR`.

### Build & CLI Usage

```bash
cargo build --release --workspace   # g0-ir and g0-ir-pytorch in target/release/
export PATH="$PWD/target/release:$PATH"

g0-ir capabilities pytorch
g0-ir pytorch crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json > /tmp/model.py
```

---

## 3. Tests

```bash
# Rust backend E2E tests (runs generated modules in plugins/pytorch/.venv)
cargo test -p g0-ir-pytorch

# Python exporter unit tests
KMP_DUPLICATE_LIB_OK=TRUE uv run --project plugins/pytorch python -m unittest discover -s plugins/pytorch
```
