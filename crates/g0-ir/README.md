# G0-IR

G0-IR is a small, typed graph format for neural-network models. Build a graph
in Rust or import it from another framework, validate and optimize it once,
then run it with the reference executor or hand it to a backend.

```text
frontends ──► G0-IR (validate, optimize) ──► backends
```

- **Frontends:** Rust builder, G0-IR JSON, PyTorch, TensorFlow, ONNX, Burn
- **Backends:** reference executor, standalone Rust source, PyTorch,
  TensorFlow, ONNX export, Core AI, CubeCL, nm_lib

This crate contains the core, the reference executor, the Rust code generator
and the `g0-ir` CLI. Framework integrations are separate
[plugins](https://github.com/tragisch/g0-ir/tree/main/plugins).
It is a personal hobby project and the API is still experimental.

## Getting started

```rust
use g0_ir::{DType, Graph, TensorType, ReferenceExecutor};

let mut graph = Graph::new("relu");
let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
let y = graph.relu("y", x)?;
graph.set_output(y)?;
let result = ReferenceExecutor::new(graph)?.execute_positional(&[&[-1., 2.]])?;
assert_eq!(result, [0., 2.]);
```

- [Rust API documentation](https://docs.rs/g0-ir)
- [JSON format](spec/g0-ir-json.md) with its [schema](spec/g0-ir-json.schema.json),
  and the [capability schema](spec/capabilities.schema.json) for external backends
- [Guides and specifications](https://github.com/tragisch/g0-ir/tree/main/docs)

The core uses only first-party Rust crates. Citation metadata is in
[CITATION.cff](CITATION.cff). Licensed under the [MIT License](LICENSE).
