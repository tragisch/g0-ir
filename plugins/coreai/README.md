# Core AI Plugin (`plugins/coreai/`)

Standalone G0-IR backend plugin (`g0-ir-coreai`) and macOS 27 verification environment (`coreai-core==1.0.0b2`).

## Profile Summary

- **Opsets:** Advertises 1–5, lowering operations from 1–3 (`MaskedSoftmax` and opset 5 additions are excluded; generic optimizer keeps unfused `Softmax` + `Where`).
- **DTypes:** `float16`, `bfloat16`, `float32`; `int32`/`int64`/`bool` allowed in verified selector/mask roles (`Gather` indices, `Where` conditions, comparisons, logical ops, `Cast`).
- **Outputs:** Single output.
- **Weights:** Inline constants; `--weights <dir>` inlines external `float32` `.girw` weights into the generated script.

## Build & Test

```bash
cargo test -p g0-ir-coreai
cargo build --release --workspace   # g0-ir and g0-ir-coreai in target/release/
```

## CLI Usage

```bash
export PATH="$PWD/target/release:$PATH"

# Inspect capability profile
g0-ir capabilities coreai

# Emit Core AI authoring script
g0-ir coreai crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json > /tmp/execution_mlp.py

# Build and verify .aimodel on macOS 27
uv run --project plugins/coreai --python 3.13 /tmp/execution_mlp.py /tmp/execution_mlp.aimodel
uv run --project plugins/coreai --python 3.13 python plugins/coreai/verify_execution_mlp.py /tmp/execution_mlp.aimodel
```
