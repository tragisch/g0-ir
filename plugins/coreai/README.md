# Core AI Plugin (`plugins/coreai/`)

Standalone G0-IR backend plugin (`g0-ir-coreai`) and macOS 27 verification environment (`coreai-core==1.0.0b2`).

## Profile Summary

- **Opsets:** Advertises 1–5, lowering operations from 1–3 (`MaskedSoftmax` and opset 5 additions are excluded; generic optimizer keeps unfused `Softmax` + `Where`).
- **DTypes:** `float16`, `bfloat16`, `float32`; `int32`/`int64`/`bool` allowed in verified selector/mask roles (`Gather` indices, `Where` conditions, comparisons, logical ops, `Cast`).
- **Outputs:** Single output.
- **Weights:** Inline constants; `--weights <dir>` inlines external `float32` `.girw` weights into the generated script.
- **Runtime graphs:** Runtime version 1 (from ONNX or PyTorch via ONNX) with symbolic dimensions; see [dynamic dimensions](#dynamic-dimensions).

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

## Native inference on Apple Silicon

The optional native Swift runtime executes authored `.aimodel` assets on macOS
27 without Python during inference. Build with the macOS 27 Xcode SDK:

```sh
bazel build -c opt --lockfile_mode=error //plugins/coreai:native_runner
bazel-bin/plugins/coreai/g0-ir-coreai-run --available-compute
bazel-bin/plugins/coreai/g0-ir-coreai-run /tmp/execution_mlp.aimodel execution_mlp --describe --compute cpu
```

Save `inputs.json` with the model's input names, shape, dtype and flattened data:

```json
{"input":{"shape":[1,2],"dtype":"float32","data":[1.0,2.0]}}
```

```sh
bazel-bin/plugins/coreai/g0-ir-coreai-run /tmp/execution_mlp.aimodel execution_mlp inputs.json --compute cpu
```

The result is a single typed tensor object. Use `--stdin` instead of the input
file for newline-delimited JSON requests served by one prepared session. Each
response contains `output` or `error`, in request order. Invalid requests can
be retried in that process.

The compute options are `auto` (default), `cpu` (CPU-only), and `gpu` / `ane`
(preferred compute units, possible fallback). `--describe` reports the
requested policy, available options, fallback semantics and model ports.
CPU-only is particularly effective for the measured small/medium FP32 dense
and multilayer models. See the [verification](verification/README.md) for
the measured scope and [benchmark procedure](benchmarks/README.md).

### Dynamic dimensions

A runtime graph keeps its symbolic dimensions in the authored model: port
dimensions become `-1`, and copy-zero Reshape targets are computed from the
input shape. Lowerings that would need a concrete runtime extent (Slice to the
end of a runtime axis, Pad, Expand, padded pooling, Reshape with `-1` beside a
runtime entry) are rejected with the node. One session then serves every
binding:

```sh
g0-ir coreai plugins/coreai/tests/fixtures/dynamic-transformer-onnx.json > /tmp/transformer.py
uv run --project plugins/coreai --python 3.13 /tmp/transformer.py /tmp/transformer.aimodel
bazel-bin/plugins/coreai/g0-ir-coreai-run /tmp/transformer.aimodel transformer --stdin \
  --signature plugins/coreai/tests/fixtures/dynamic-transformer-onnx.json
```

`--signature` reads the runtime graph's input dimensions and bounds. A model
with dynamic dimensions requires it: the authored model only marks dimensions
as dynamic, and Core AI may abort the process on inputs that disagree on a
runtime dimension, so the session rejects such requests before any write.
Input storage is sized for the current binding. The `cpu` policy is refused
for dynamic models: with coreai-core 1.0.0b2 on macOS 27.4 the CPU-only
specialization returned a batched MatMul with wrong extents inside the
transformer, while `auto`, `gpu` and `ane` were correct. The plan is in
[docs/plans/coreai-dynamic.md](../../docs/plans/coreai-dynamic.md).

### Swift API

The `native_session` Bazel target produces `CoreAIRuntimeSession.swiftmodule`
and `libCoreAIRuntimeSession.a` under `bazel-bin/plugins/coreai/native/`.
Link both using the same macOS 27 SDK and Swift compiler. For example:

```swift
import Foundation
import CoreAIRuntimeSession

let session = try await PreparedSession(
    modelURL: URL(fileURLWithPath: "/tmp/execution_mlp.aimodel"),
    entrypoint: "execution_mlp",
    policy: .cpu
)
let input = try Tensor(shape: [1, 2], values: .float32([1, 2]))
let prediction = try await session.execute(["input": input])
await session.close()
```

Use the session repeatedly with tensors matching `inputPorts` and read the
independent typed `Tensor` returned by `execute`. The session serializes
concurrent inference requests, validates all input descriptors before writing
prepared input buffers, and releases owned resources on `close`. `resources`
reports logical owned input allocations, preparations, bytes and successful
calls. OS specialization and driver-internal allocations are outside these
counts. Explicit half types and int32/int64/bool roles match the existing
authoring profile. The native session API carries typed arrays directly. The
JSON runner uses finite JSON floating-point data.
