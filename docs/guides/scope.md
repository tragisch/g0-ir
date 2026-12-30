# Current limits and possible uses

What G0-IR supports today is listed in the [capability matrix](capabilities.md)
and the [specifications](../specifications/README.md). This page collects what
is still missing and where G0-IR could be used beyond machine learning.

## Application domains

The fit of each domain depends on its required operations, value types and
execution backend. See the [IR design](../specifications/graph.md) and
[operation contracts](../specifications/operations.md) for the supported model. A static
extension adds operations, types or backends to the tensor DAG. A model
extension adds IR concepts such as loops or runtime shapes. A separate
profile introduces non-tensor semantics.

| Use Case | Fit | Main Prerequisites |
| --- | --- | --- |
| Machine-learning inference | Current subset | MLPs, CNNs and Transformer blocks run today, also with runtime shapes on some backends; native low-bit kernels later |
| Digital signal processing | Static / Model extension | FFT/IFFT, complex dtypes, streaming metadata, real-time backend |
| Scientific simulation | Static / Model extension | Sparse tensors, multi-output ops, iteration/scan (executable `float64` and elementwise transcendentals exist) |
| Financial mathematics | Static / Model extension | Distributions, explicit PRNG state, iteration, reproducible float backends (executable `float64` and `Exp`/`Log`/`Sqrt`/`Pow` exist) |
| Node-based graphics | Static / Model extension | Vector/image/texture types, sampling, clamp/mix, shader/image backends |
| RealityKit / GPU simulation | Separate profile | ComputeGraph buffers/textures, time/phase uniforms, dynamic cardinality |
| ETL and data pipelines | Separate profile | Records, tables, strings, nullability, `Map`/`Filter`/`Join`/`GroupBy`, windowing |
| Cryptography | Static extension | Fixed-width unsigned integers/bitvectors, XOR/shifts/rotates, constant-time backends |
| Deterministic rule engines | Static / Model extension | Comparisons, boolean logic, `Where`, strings/enums, optional short-circuit regions |

## Current limits and roadmap

See the [release roadmap](../roadmap.md) for planned additions and the [capability matrix](capabilities.md) for supported operations.

- **Dynamic shapes:** Static templates bind dimensions at load time. [Runtime v1](../specifications/runtime-shapes.md) supports fixed-rank tensors with named and unknown extents and concrete plan reuse.
- **State and control flow:** State pairs support delayed feedback between steps. [Runtime v2](../specifications/scan-program.md) covers bounded forward Scan with one carry and one sequence, and [runtime v3](../specifications/region-program.md) typed If/While regions in the reference executor. Region support in backends and importers is still open.
- **Additional data types.** `float64` runs end to end (constants, `.girw` weights, reference executor, `rust` and PyTorch backends, PyTorch import). [Core AI](../../plugins/coreai/README.md) emits `float16`, `bfloat16` and `float32` with role restrictions on integers and booleans. The [nm_lib profile](../../plugins/nm_lib/src/nm_lib.profile.json) promotes half types to `float32` and also lists `int64` and `bool`. Profile acceptance alone does not establish runtime support. Complex numbers, sparse tensors, and structured types (tables, strings) are separate profiles.
- **Extended numerics:** Elementwise math is available (`Exp`, `Log`, `Sqrt`, `Erf`, `Pow`, `Sin`, `Cos`, `Abs`, `Min`/`Max`, `Clip`, `ReduceMin`, `ArgMax`). Still missing: FFT/IFFT, probability distributions and random numbers, and ops such as `CumSum` or `TopK`.
- **Low-bit kernels:** Linearly quantized weights (`int4`/`uint4`/`int8`/`uint8`) run in the reference executor and the `rust` backend, which embeds them packed and dequantizes them to `float32` once on first use. Integer arithmetic (int8 kernels, quantized activations) and quantization in the plugin backends are still outstanding.
- **Streaming & real-time:** State pairs with `depth` give fixed delay lines; no metadata for streaming pipelines (rates, block sizes, latency).
- **GPU/compute profiles:** RealityKit compute graphs, textures, and time uniforms are a separate profile outside the tensor DAG model.

Future extensions need versioned operation semantics, explicit types and state
contracts, backend capability profiles, and structural and numerical tests.
