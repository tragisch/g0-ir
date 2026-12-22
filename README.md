# G0-IR

G0-IR (Graph Zero – Intermediate Representation) is a shared computational
graph IR for model exchange across frameworks and deployment targets.

**One IR, many frontends and backends.** Import a model from PyTorch, TensorFlow or ONNX,
build it in Rust or exchange it as JSON, then execute it or generate code for a
compatible target. The core validates and optimizes typed tensor graphs, including
runtime shapes and bounded Scan programs, and has no third-party Rust dependencies.

The API is experimental, the JSON format and opsets are versioned, and
breaking changes are recorded in the [CHANGELOG](docs/CHANGELOG.md).

## Release status

| Component                                               | Version | Publication status |
| ------------------------------------------------------- | ------- | ------------------ |
| G0-IR                                                   | 0.6.0   | In preparation     |
| [G0-IR](https://crates.io/crates/g0-ir/0.5.0)            | 0.5.0   | Published          |
| [vex-format](https://crates.io/crates/vex-format/0.1.0) | 0.1.0   | Published          |

See the [installation guide](docs/guides/installation.md) for available
installation methods.

## Architecture

```mermaid
flowchart LR
    subgraph Frontends
        F1[Rust builder]
        F2[PyTorch import]
        F3[JSON / custom]
        F4[TensorFlow import]
        F5[ONNX import]
    end

    subgraph Core["G0-IR Core"]
        V[validate] --> O[optimize] --> C[capability check] --> P[execution and memory plan]
    end

    subgraph Backends
        B1[Reference executor]
        R[Standalone Rust]
        B2[coreai]
        B3[pytorch]
        B4[nm_lib]
        B5[tensorflow]
        B6[ONNX export]
    end

    W[(.girw weights)] -.-> V

    F1 & F2 & F3 & F4 & F5 --> V
    V --> B1
    P --> R & B2 & B3 & B4 & B5 & B6
```

## Quickstart

Install the CLI using the [installation guide](docs/guides/installation.md),
then create and execute a graph with the [standalone quickstart](docs/guides/quickstart.md).

- [Why G0-IR?](docs/guides/introduction.md)
- [CLI and visualization](docs/guides/cli.md) and [Rust API](docs/guides/rust-api.md)
- [Backend capabilities](docs/guides/capabilities.md) and [current limitations](docs/guides/scope.md)

## Examples and verification

- [Examples for Rust, PyTorch and TensorFlow](examples/README.md)
- [Backend conformance](docs/specifications/conformance.md#conformance-corpus)
- [Performance measurements](benchmarks/RESULTS.md)

## Documentation and development

- [Contributing](.github/CONTRIBUTING.md) and [security reporting](.github/SECURITY.md)
- [Code of conduct](.github/CODE_OF_CONDUCT.md)
- [Documentation index](docs/README.md) and [specifications](docs/specifications/README.md)
- [G0-IR crate](crates/g0-ir/README.md) and [vex-format crate](https://github.com/tragisch/vex-format/tree/v0.1.0)
- [JSON interchange specification](crates/g0-ir/spec/g0-ir-json.md)
- [Plugin development](plugins/README.md)
- [Requirements and verification](docs/verification/README.md)

Run `cargo test --locked --workspace --all-targets` or `bazel test //...`
with Bazelisk. See [native test instructions](docs/native-tests.md) for
toolchains, optional backends and individual test evidence.

## License

Licensed under the [MIT License](LICENSE).
