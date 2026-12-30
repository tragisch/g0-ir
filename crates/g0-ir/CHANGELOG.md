# Changelog

## [0.9.0] – release candidate, unreleased

### Core and formats

- Region programs (runtime envelope version 3): typed If and While regions over concrete graphs with explicit captures, one iteration budget per invocation and a canonical JSON form, executed by the reference executor and accepted by `g0-ir check`, `json` and `run`.
- PyTorch load-time templates convert to runtime graphs in the core (`RuntimeGraph::from_template`).
- `Backend::emit_scan` lets backends serve runtime version 2 Scan programs; `plugin::serve` dispatches to it only when a profile advertises version 2. `ScanModel` exposes its body, port names and length.
- Backend plan preparation is separate from session caching.
- JSON format v4, opsets 1–5, capability profile version 1 and plugin protocol version 1 are retained.

### Frontends

- Burn (optional, `burn-capture` library, Burn 0.22.1): captures trained static Burn models in inference form as G0-IR graphs with parameter identity and external weights. Dynamic shapes are out of scope for Burn.
- ONNX: `torch.onnx.export` models with dynamic batch and sequence size import as runtime graphs (Unsqueeze, LayerNormalization and Div included).

### Backends

- CubeCL (optional, native Metal on Apple Silicon): static FP32 graphs with rank-4 MatMul, Div, LayerNorm, multi-head transformer blocks and Tanh; a runtime session for changing shapes with runtime-size kernels and shared weights; runtime version 1 graphs and runtime version 2 Scan programs in the plugin and runner.
- Core AI: faster native inference with session recovery; runtime graphs with dynamic dimensions run in one native session for changing bindings, checked against the runtime graph signature. The CPU-only policy is refused for dynamic models because of a Core AI beta defect.

### Verification

- Cross-backend comparisons of trained Burn models (Burn Metal, reference, generated Rust, CubeCL, Core AI), dynamic transformer evidence on CubeCL and Core AI, and Mantra requirement and architecture records for each stage.
- Linux evidence for the optional Burn comparison and the release candidate run remain open.

## [0.6.0]

### Core and formats

- Runtime tensor shapes with fixed, named and unknown extents, runtime shape specialization, and runtime envelope version 1.
- Bounded forward Scan programs with one carry and one sequence (runtime envelope version 2), supported by the reference executor and standalone Rust.
- Static JSON format v4, opsets 1–5, capability profile version 1 and plugin protocol version 1 are retained.

### Execution and integration

- Optional ONNX import and export using the official ONNX Python package, targeting IR 10 and standard-domain opset 18 within the documented conversion profile.
- Static model conversion, dynamic attention, shape-derived reshape, external weights and a custom Scan RNN. The pinned ONNX Runtime and ONNX reference evaluator have a zero-length Scan limitation.
- No new Rust core dependencies.

### Verification

- Runtime and interchange conformance tests, static performance regression evidence, and Mantra requirements and architecture records.

## [0.5.0]

Initial public release under the MIT license.

### Core and formats

- Typed static computational graphs with Opsets 1–5, validation, optimization and execution planning.
- JSON format v4 with symbolic dimension templates and support for reading earlier format versions.
- Recurrent state with configurable delays and multiple graph outputs.
- External `.girw` weight packages with checksums and support for linear quantization.

### Execution and integration

- Reference executor and standalone Rust code generation, including `float64`, buffer reuse and packed weights.
- Capability profiles and a plugin protocol for external frontends and backends.
- PyTorch, TensorFlow, Core AI and nm_lib plugins in the source repository.
- CLI for graph execution, export, weight inspection and VeX visualization via `vex-format` 0.1.0.

### Verification

- Typed numerical conformance corpus and reproducible performance benchmarks.
- Cargo and Bazel builds with Mantra requirements traceability.
