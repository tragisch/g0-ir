# Versioning and stability

## Versioning & Stability

| Surface | Version | Changes when |
| --- | --- | --- |
| G0-IR JSON layout | `format_version` (4) | Document structure changes |
| Runtime envelope | `runtime_version` (1–2) | Runtime document or program contract changes |
| Operations & semantics | `opset_version` (1–5) | Operations are added or extended |
| Capability profile | `profile_version` (1) | Existing field meaning changes |
| Plugin protocol | `G0_IR_PLUGIN_PROTOCOL` (1) | CLI flags or stream contract changes |
| Rust crate API | Cargo semver (`0.x`) | Public API changes |

- Public stable modules: crate root re-exports, `backends`, `cli`, `plugin`, `serialization::json`, `graph`, `types`, `weights`, `optimizer`, `validation`.
- `#[non_exhaustive]` enums/structs (`Operation`, `DType`, `WeightStorageDType`, `TensorData`, `TensorValue`, `TensorType`, `BackendError`, `BackendOutput`, `Capabilities`, `OperationLimits`, `ProfileRule`, `EmitOptions`, `OutputFile`, `JsonError`) must be matched with a wildcard arm and constructed via builder methods.

### Matching public types

Graph construction, validation, optimization, execution and weight loading
can gain new failure modes as opsets evolve. Match the errors you handle
and propagate other variants of `GraphError`, `ValidationError`, `OptimizeError`,
`ExecutorError` and `WeightPackageError`. The same rule applies to
`ProfileError`, `BackendError` and `JsonError`.

`AttributeValue`, `Quantization`, `QuantizationScheme`, `QuantizationGranularity`
and `QuantizedStorageDType` remain exhaustive. Backend implementations can
check every representation at compile time. Adding a variant to these
types requires a breaking release. VeX nodes and edges remain constructible
with struct literals so writers can supply every layout field explicitly.
