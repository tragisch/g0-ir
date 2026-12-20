# `nm_lib` Plugin (`plugins/nm_lib/`)

Standalone G0-IR backend plugin (`g0-ir-nm_lib`) and C-API FFI session adapter (`g0_ir_nm_lib::session::NmLibSession`). Can be moved directly into the `nm_lib` repository by pointing `g0-ir` in `Cargo.toml` to a git or path dependency.

## 1. CLI Backend Plugin (`g0-ir-nm_lib`)

Validates, optimizes, and checks a graph against [`src/nm_lib.profile.json`](src/nm_lib.profile.json), then emits canonical prepared G0-IR JSON:

```bash
cargo test -p g0-ir-nm_lib
cargo build --release --workspace   # g0-ir and g0-ir-nm_lib in target/release/

export PATH="$PWD/target/release:$PATH"
g0-ir capabilities nm_lib
g0-ir nm_lib crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json
```

## 2. C-API FFI Session (`--features ffi`)

Links `libnm_api_static.a` from `NM_LIB_STATIC_DIR` (otherwise the sibling `../NN [C]/bazel-bin/app/nm_lib/ffi` relative to the G0-IR root, then the legacy 14_NN location) and exposes `NmLibSession`:

```bash
NM_LIB_STATIC_DIR="/path/to/NN [C]/bazel-bin/app/nm_lib/ffi" \
  cargo test -p g0-ir-nm_lib --features ffi
```

### MNIST example

Build the static archive in the external nm_lib workspace with
`bazel build //app/nm_lib/ffi:nm_api_static` and set `NM_LIB_STATIC_DIR` as
above. From the G0-IR root, pass a weighted classifier with 784 float
inputs and ten scores per image, followed by two headerless files.
Store each flattened input as 784 little-endian float32 values in the
model's expected normalization and each corresponding label as one byte
from 0 to 9, in the same order.

For a reproducible FFI smoke test, create three synthetic images and
reference labels with the PyTorch plugin environment. This checks the
pipeline only. Measuring MNIST accuracy requires a trained model and real
test data.

```sh
uv sync --locked --project plugins/pytorch --python 3.14
plugins/pytorch/.venv/bin/python - <<'PY'
from pathlib import Path
import torch
from plugins.pytorch.torch_to_g0_ir import export_model

d = Path("target/mnist-smoke")
d.mkdir(parents=True, exist_ok=True)
torch.manual_seed(42)
model = torch.nn.Sequential(torch.nn.Linear(784, 10), torch.nn.Softmax(dim=-1)).eval()
x = torch.rand(3, 784)
export_model(model, (x[:1],), output_path=d / "model.json")
(d / "inputs.bin").write_bytes(x.numpy().astype("<f4").tobytes())
(d / "labels.bin").write_bytes(bytes(model(x).argmax(1).tolist()))
PY
cargo run --locked -p g0-ir-nm_lib --features ffi --example mnist_nmlib -- \
  target/mnist-smoke/model.json target/mnist-smoke/inputs.bin target/mnist-smoke/labels.bin
```
