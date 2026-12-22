# Changelog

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
