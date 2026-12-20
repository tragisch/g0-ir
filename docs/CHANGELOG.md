# Changelog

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
