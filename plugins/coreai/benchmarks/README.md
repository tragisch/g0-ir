# Native Core AI comparison

Use the same Apple Silicon host, macOS 27 SDK and pinned authoring environment
for Core AI, generated Rust and CubeCL measurements. The comparison materializes
all outputs on the host. One first call, ten warmups and 100 measured calls
run in each process. Four rounds rotate backend order.

From the repository root:

```sh
bazel build -c opt --lockfile_mode=error //plugins/coreai:native_runner //plugins/coreai:native_benchmark //plugins/coreai:g0-ir-coreai //crates/g0-ir:g0-ir
```

From `plugins/cubecl`:

```sh
bazel build -c opt --lockfile_mode=error //:g0-ir-cubecl-bench
```

Run the comparison from the repository root using the archived prototype
fixtures (their graph and binary inputs/reference outputs are hashed in the
local `evidence/coreai/prototypes/` archive). Choose a new output directory.

```sh
plugins/coreai/.venv/bin/python -B plugins/coreai/benchmarks/compare.py \
  --root "$PWD" --dense evidence/coreai/prototypes/dense \
  --mlp evidence/coreai/prototypes/mlp --output evidence/coreai/comparison-run \
  --cli bazel-bin/crates/g0-ir/g0-ir \
  --emitter bazel-bin/plugins/coreai/g0-ir-coreai \
  --native bazel-bin/plugins/coreai/g0-ir-coreai-bench \
  --cube plugins/cubecl/bazel-bin/g0-ir-cubecl-bench
```

The script uses the four original trained dense fixtures, the original
four-layer synthetic MLP, and three concrete ONNX attention bindings with
independent ORT outputs. It authors and compiles equivalent graphs using the
current emitters and executes every accepted path. The native runner supports
auto, CPU-only, GPU and Neural Engine preferences when available. Python
auto/CPU-only creates a fresh input NDArray and copies the result per call.
The Swift session updates persistent input buffers and returns independent
outputs. CubeCL runs its current auto kernel choice with persistent buffers.
Generated Rust receives host input slices and materializes result vectors.

Inspect `summary.csv`, per-process raw data, source and binary hashes,
fixture hashes and environment in `metadata.json`. Native sample columns
are sample index, latency ns, maximum error, preparation ns, logical input
allocations, owned input bytes, host output bytes, host input bytes, model
load ns (including specialization when needed), function load ns and input
preparation ns. CubeCL sample columns use its existing benchmark layout.
Python sample columns contain index, latency ns, error and setup ns. Rust
records index, latency ns and error. The warm window excludes model loading,
authoring, process startup, file parsing and output correctness comparison.

Collect Core AI call labels separately, outside performance measurements:

```sh
plugins/coreai/.venv/bin/python -B plugins/coreai/benchmarks/profile.py \
  evidence/coreai/comparison-run/dense128/model.aimodel probe \
  evidence/coreai/comparison-run/dense128/inputs.json cpu
```

The Python profiler exposes runtime call labels for the equivalent model and
specialization. Native preference and availability fields alone do not
establish actual hardware placement. Cache states may vary across processes.
