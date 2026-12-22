# G0-IR

G0-IR is a shared computational graph IR for model exchange across frameworks
and deployment targets. It represents typed directed graphs with explicit tensor
types, shapes and operation versions, including runtime shapes and bounded Scan programs.

**One IR, many frontends and backends.** Build or import a graph once, then
validate, optimize, execute or lower it to a compatible target.

## Frontends and backends

```text
Frontends          Shared IR            Backends
                                        ┌─ Rust reference executor
Rust API     ─┐                         ├─ Standalone Rust
G0-IR JSON   ─┼─► G0-IR ────────────────┼─ PyTorch
PyTorch      ─┤   validate / optimize   ├─ TensorFlow
TensorFlow   ─┤                         ├─ Core AI
ONNX         ─┘                         ├─ nm_lib
                                        └─ ONNX export
```

Model conversion depends on importer coverage and backend capabilities. For example:

| From | To | Output |
| --- | --- | --- |
| PyTorch | TensorFlow | `tf.Module` |
| TensorFlow | PyTorch | `torch.nn.Module` |
| PyTorch or TensorFlow | Rust | Standalone Rust source |
| Rust API or JSON | Reference executor | Direct execution |
| ONNX | Rust | Standalone Rust source |
| Rust API or JSON | ONNX | ONNX model |

The Rust executor, Rust emitter and CLI are included in this crate. Framework
integrations are installed separately as [plugins](https://github.com/tragisch/g0-ir/tree/main/plugins).
[Cross-framework tests](https://github.com/tragisch/g0-ir/blob/main/docs/specifications/conformance.md#pytorch-and-tensorflow-conversion-tests)
cover PyTorch ↔ TensorFlow conversions.

## Getting started

For the published version add `g0-ir = "0.5"` to your Cargo dependencies.
Use a path dependency for the 0.6.0 candidate. See the [Rust API documentation](https://docs.rs/g0-ir).

Use the [JSON format specification](spec/g0-ir-json.md) and its
[document schema](spec/g0-ir-json.schema.json) or construct graphs
through the public Rust API. External backends use the
[capability schema](spec/capabilities.schema.json).

```rust
use g0_ir::{DType, Graph, TensorType, ReferenceExecutor};

let mut graph = Graph::new("relu");
let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
let y = graph.relu("y", x)?;
graph.set_output(y)?;
let result = ReferenceExecutor::new(graph)?.execute_positional(&[&[-1., 2.]])?;
assert_eq!(result, [0., 2.]);
# Ok::<(), Box<dyn std::error::Error>>(())
```

The packaged core and VeX writer use only first-party Rust crates. The
complete source release contains the external plugins, operation contracts,
requirements matrix, design reviews and revision-specific verification
reports. Match the Git commit in `.cargo_vcs_info.json` with the source and
evidence archive for this version.

Citation metadata is in [CITATION.cff](CITATION.cff).

Licensed under the [MIT License](LICENSE).
