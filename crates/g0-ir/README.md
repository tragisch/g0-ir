# G0-IR

G0-IR represents static directed computational graphs with explicit tensor
types, shapes and operation versions. The library provides graph construction,
validation, optimization, reference execution, standalone Rust emission and
versioned JSON exchange. The CLI provides the same core operations.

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
