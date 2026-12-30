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
| G0-IR                                                   | 0.9.0   | Release candidate, unreleased |
| [G0-IR](https://crates.io/crates/g0-ir/0.5.0)            | 0.5.0   | Published          |
| [vex-format](https://crates.io/crates/vex-format/0.1.0) | 0.1.0   | Published          |

See the [installation guide](docs/guides/installation.md) for available
installation methods.

## Architecture

Target architecture. Dashed paths indicate planned integrations or
runtime-dependent hardware options. See the [roadmap](docs/roadmap.md).

```mermaid
flowchart TB
    subgraph Sources["Authoring and interchange"]
        F1[Rust builder]
        F2[PyTorch import]
        F3[TensorFlow import]
        F4[Burn import · 0.9]
        J[G0-IR JSON]
        ONNX[ONNX]
        W[(.girw weights)]
    end

    subgraph Core["G0-IR Core"]
        G[Typed graph IR] --> V[Validate]
        V --> O[Optimize] --> C[Capability check] --> P[Execution and memory plan]
        V --> REF[Reference executor]
    end

    subgraph Backends
        R[Standalone Rust]
        CA[Core AI]
        PT[PyTorch]
        NM[nm_lib]
        TF[TensorFlow]
        CL[CubeCL]
    end

    subgraph Hardware["Hardware and compute runtimes"]
        CPU[CPU]
        Metal[Apple GPU · Metal]
        ANE[Apple Neural Engine]
        CUDA[NVIDIA GPU · CUDA]
        Vulkan[Vulkan GPU]
        ROCm[AMD GPU · ROCm]
    end

    F1 & F2 & F3 & W --> G
    F4 -.-> G
    J <--> G
    ONNX <--> G
    P --> R & CA & PT & NM & TF & CL

    REF & R & CA & PT & NM & TF --> CPU
    CA -.-> Metal & ANE
    PT -.-> Metal & CUDA & ROCm
    TF -.-> CUDA
    CL --> Metal
    CL -.-> CPU & CUDA & Vulkan & ROCm
```

## Quickstart

Install the CLI using the [installation guide](docs/guides/installation.md),
then create and execute a graph with the [standalone quickstart](docs/guides/quickstart.md).

- [Why G0-IR?](docs/guides/introduction.md)
- [CLI and visualization](docs/guides/cli.md) and [Rust API](docs/guides/rust-api.md)
- [Backend capabilities](docs/guides/capabilities.md) and [current limitations](docs/guides/scope.md)
- [Optional CubeCL Metal backend](plugins/cubecl/README.md)

## Examples

- [Examples for Rust, PyTorch and TensorFlow](examples/README.md)
- [Backend conformance](docs/specifications/conformance.md#conformance-corpus)

## Documentation and development

- [Contributing](.github/CONTRIBUTING.md) and [security reporting](.github/SECURITY.md)
- [Code of conduct](.github/CODE_OF_CONDUCT.md)
- [Documentation index](docs/README.md) and [specifications](docs/specifications/README.md)
- [G0-IR crate](crates/g0-ir/README.md) and [vex-format crate](https://github.com/tragisch/vex-format/tree/v0.1.0)
- [JSON interchange specification](crates/g0-ir/spec/g0-ir-json.md)
- [Plugin development](plugins/README.md)
- [Requirements and verification](docs/verification/README.md)
- [Developer benchmark runner](benchmarks/README.md) for measurements on local hardware

Run `cargo test --locked --workspace --all-targets` or `bazel test //...`
with Bazelisk. See [native test instructions](docs/native-tests.md) for
toolchains, optional backends and individual test evidence.

## License

Licensed under the [MIT License](LICENSE).
