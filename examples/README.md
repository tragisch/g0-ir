# Examples

Start with a framework-independent Rust graph or import a model from a
supported frontend.

## Rust API

Run from the repository root with Cargo:

| Example | Command | Purpose |
| --- | --- | --- |
| [Simple MLP](../crates/g0-ir/examples/simple_mlp.rs) | `cargo run --locked --example simple_mlp` | Build and serialize a graph |
| [MLP visualization](../crates/g0-ir/examples/simple_mlp_dot.rs) | `cargo run --locked --example simple_mlp_dot` | Generate [Graphviz DOT](../crates/g0-ir/examples/assets/simple_mlp.dot) and view its [rendering](../crates/g0-ir/examples/assets/simple_mlp.dot.png) |
| [MNIST architecture](../crates/g0-ir/examples/mnist_pipeline.rs) | `cargo run --locked --example mnist_pipeline` | Define and validate a structural model |
| [External backend](../crates/g0-ir/examples/external_backend.rs) | `cargo run --locked --example external_backend -- mermaid crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json` | Extend G0-IR with a custom backend |

## Framework integration

- [PyTorch TinyModel](pytorch_tinymodel/README.md) — import, execute and emit code.
- [PyTorch Transformer](pytorch_transformer/README.md) — compare a masked encoder across backends.
- [TensorFlow TinyModel](tensorflow_tinymodel/README.md) — import a Keras model and round-trip to TensorFlow.

For performance workloads, see the [benchmarks](../benchmarks/README.md).
