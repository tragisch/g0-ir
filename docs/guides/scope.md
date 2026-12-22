# Scope and capabilities

## Capabilities

- Static directed acyclic graphs with explicit tensor contracts and opset versioning (`opset_version` 1–5)
- JSON interchange format v4 (backwards-compatible reader for v1–v3), with templates whose symbolic dimensions are bound at load time
- [Runtime tensor shapes](../specifications/runtime-shapes.md) and [bounded Scan programs](../specifications/scan-program.md) in the reference executor and Rust backend
- Explicit recurrent state (`graph.state`, optional delay `depth`) with step execution in the reference executor and the `rust` backend
- Conformance corpus with a reusable test helper (`g0_ir::conformance`) for checking backend acceptance and execution against its capability profile
- Deterministic `.girw` v2 weight packages (64-byte aligned, XXH64 checksums)
- Graph visualization through Graphviz DOT and [native VeX documents](../specifications/cli.md#vex-documents)
- Conservative backend-neutral optimizer: dead-node elimination, identity `Reshape`/`Transpose` removal, constant folding, data-movement chain collapse, and optional `MaskedSoftmax` fusion
- `ReferenceExecutor`: executes Opset 1–5 graphs (single or multiple outputs) on `float32`, `float64`, emulated `float16`/`bfloat16`, `int32`/`int64`, `bool`, and linearly quantized (`int4`, `uint4`, `int8`, `uint8`) external constants
- Built-in `rust` backend (`g0-ir rust`): dependency-free static Rust source emitter (`std` reference backend); embeds `float32`, `float64` and linearly quantized `.girw` weights (`--weights`)
- External plugins in [`plugins/`](../../plugins/README.md):
  - [`plugins/coreai/`](../../plugins/coreai/README.md): `g0-ir-coreai` backend (Core AI Python / `.aimodel`)
  - [`plugins/pytorch/`](../../plugins/pytorch/README.md): `g0-ir-import-pytorch` frontend + `g0-ir-pytorch` backend (`torch.nn.Module`)
  - [`plugins/tensorflow/`](../../plugins/tensorflow/README.md) imports TensorFlow SavedModels and Python models and emits trainable `tf.Module` code.
  - [`plugins/onnx/`](../../plugins/onnx/README.md): conversion of supported static, runtime-shape and Scan models in both directions
  - [`plugins/nm_lib/`](../../plugins/nm_lib/README.md): `g0-ir-nm_lib` backend + C-API FFI session

## Application domains

The fit of each domain depends on its required operations, value types and
execution backend. See the [IR design](../specifications/graph.md) and
[operation contracts](../specifications/operations.md) for the supported model. A static
extension adds operations, types or backends to the tensor DAG. A model
extension adds IR concepts such as loops or runtime shapes. A separate
profile introduces non-tensor semantics.

| Use Case | Fit | Main Prerequisites |
| --- | --- | --- |
| Machine-learning inference | Current subset | Static MLPs, CNNs, runtime-shape attention and bounded Scan RNNs; native low-bit kernels remain planned |
| Digital signal processing | Static / Model extension | FFT/IFFT, complex dtypes, streaming metadata, real-time backend |
| Scientific simulation | Static / Model extension | Sparse tensors, multi-output ops, iteration/scan (executable `float64` and elementwise transcendentals exist) |
| Financial mathematics | Static / Model extension | Distributions, explicit PRNG state, iteration, reproducible float backends (executable `float64` and `Exp`/`Log`/`Sqrt`/`Pow` exist) |
| Node-based graphics | Static / Model extension | Vector/image/texture types, sampling, clamp/mix, shader/image backends |
| RealityKit / GPU simulation | Separate profile | ComputeGraph buffers/textures, time/phase uniforms, dynamic cardinality |
| ETL and data pipelines | Separate profile | Records, tables, strings, nullability, `Map`/`Filter`/`Join`/`GroupBy`, windowing |
| Cryptography | Static extension | Fixed-width unsigned integers/bitvectors, XOR/shifts/rotates, constant-time backends |
| Deterministic rule engines | Static / Model extension | Comparisons, boolean logic, `Where`, strings/enums, optional short-circuit regions |

## Current limits and roadmap

Mantra contracts cover [dynamic computation](../requirements/dynamic-computation.md) and [complementary roadmap work](../requirements/roadmap.md).

- **Dynamic shapes:** JSON templates declare symbolic dimensions (`"N"`, `"B*5"`) that are bound when the graph is loaded (`--dim N=8`); the PyTorch importer writes them for `--dynamic-dim`. Runtime envelope v1 supports fixed, named and unknown extents, with constraints and specialization described in its contract.
- **State and control flow:** Explicit recurrent state pairs with a step API (`ReferenceExecutor::execute_step`, generated `step_<name>`), optionally delayed by `depth` steps (a delay line); the graph itself stays a DAG. Runtime envelope v2 adds a bounded forward Scan with one carry and one sequence. General loops and conditional execution remain planned.
- **Additional data types.** `float64` runs end to end (constants, `.girw` weights, reference executor, `rust` and PyTorch backends, PyTorch import). [Core AI](../../plugins/coreai/README.md) emits `float16`, `bfloat16` and `float32` with role restrictions on integers and booleans. The [nm_lib profile](../../plugins/nm_lib/src/nm_lib.profile.json) promotes half types to `float32` and also lists `int64` and `bool`. Profile acceptance alone does not establish runtime support. Complex numbers, sparse tensors, and structured types (tables, strings) are separate profiles.
- **Extended numerics:** Elementwise math is available (`Exp`, `Log`, `Sqrt`, `Erf`, `Pow`, `Sin`, `Cos`, `Abs`, `Min`/`Max`, `Clip`, `ReduceMin`, `ArgMax`). Still missing: FFT/IFFT, probability distributions and random numbers, and ops such as `CumSum` or `TopK`.
- **Low-bit kernels:** Linearly quantized weights (`int4`/`uint4`/`int8`/`uint8`) run in the reference executor and the `rust` backend, which embeds them packed and dequantizes them to `float32` once on first use. Integer arithmetic (int8 kernels, quantized activations) and quantization in the plugin backends are still outstanding.
- **Streaming & real-time:** State pairs with `depth` give fixed delay lines; no metadata for streaming pipelines (rates, block sizes, latency).
- **GPU/compute profiles:** RealityKit compute graphs, textures, and time uniforms are a separate profile outside the tensor DAG model.

Future extensions need versioned operation semantics, explicit types and state
contracts, backend capability profiles, and structural and numerical tests.
