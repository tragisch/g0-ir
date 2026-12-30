# G0-IR

G0-IR is a small, typed graph format for neural-network models. I use it to
move a model between frameworks, run it with a plain Rust reference
implementation, and try out different backends on my own hardware.

It is a personal hobby project. The API is still experimental and can change
between versions.

```mermaid
flowchart LR
    In["PyTorch · TensorFlow · ONNX · Burn<br/>Rust builder · JSON"] --> IR["G0-IR<br/>validate · optimize"]
    IR --> Out["Reference executor · Rust code<br/>PyTorch · TensorFlow · ONNX<br/>Core AI · CubeCL · nm_lib"]
```

## Status

The latest version on crates.io is [0.5.0](https://crates.io/crates/g0-ir/0.5.0).
This repository is at 0.9.0, a release candidate that is not published yet. It
adds ONNX, runtime shapes, Scan/If/While, the CubeCL and Core AI backends and
the Burn frontend; see the [CHANGELOG](docs/CHANGELOG.md).

## Try it

```sh
cargo install --locked --path crates/g0-ir
g0-ir --help
```

Then follow the [quickstart](docs/guides/quickstart.md) to build and run a
first graph. Or use the Rust API directly:

```rust
use g0_ir::{DType, Graph, TensorType, ReferenceExecutor};

let mut graph = Graph::new("relu");
let x = graph.input("x", TensorType::new(DType::Float32, [2]))?;
let y = graph.relu("y", x)?;
graph.set_output(y)?;
let result = ReferenceExecutor::new(graph)?.execute_positional(&[&[-1., 2.]])?;
assert_eq!(result, [0., 2.]);
```

## Where to go next

- [Guides](docs/README.md): installation, CLI, frontends, backends, limitations
- [Rust API on docs.rs](https://docs.rs/g0-ir)
- [JSON format](crates/g0-ir/spec/g0-ir-json.md), for writing a frontend in another language
- [Plugins](plugins/README.md) and [examples](examples/README.md)

## Development

```sh
cargo test --locked --workspace --all-targets
```

Contributions and bug reports are welcome, see [CONTRIBUTING](.github/CONTRIBUTING.md).

## License

MIT, see [LICENSE](LICENSE).
