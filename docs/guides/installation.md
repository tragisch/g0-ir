# Installation

Use Rust 1.85 or newer, Cargo and a linker. Development uses the pinned
toolchains in [CONTRIBUTING](../../.github/CONTRIBUTING.md).

## CLI users

Install from the source checkout, from the repository root:

```sh
cargo install --locked --path crates/g0-ir
g0-ir --help
```

Install the published 0.5.0 release from crates.io with:

```sh
cargo install --locked g0-ir --version 0.5.0
```

Cargo installs the executable in its bin directory (normally `~/.cargo/bin`); add it to `PATH`.
The help command prints the available commands. The [quickstart](quickstart.md)
works in any directory with the CLI installed.

Releases are tested on macOS ARM64 and Linux x86-64. Other targets usually
build the core but are not tested.

Graphviz is optional: install it to render a DOT export with `dot -Tpng`.
VeX is optional: export works without the application; open `.vex` files
in a VeX installation that reads v2 documents.

## Frontend developers

A frontend can write G0-IR JSON in any language. In Rust, depend on the crate;
for the unpublished 0.9.0 candidate use a path dependency on the checkout:

```toml
[dependencies]
g0-ir = { path = "/path/to/G0-IR/crates/g0-ir" }
```

For framework imports install the relevant Python environment from the repository root:

```sh
uv sync --locked --project plugins/pytorch --python 3.14
uv sync --locked --project plugins/tensorflow --python 3.12
export PATH="$PWD/plugins/pytorch:$PWD/plugins/tensorflow:$PATH"
```

For ONNX import and export, follow the [ONNX plugin setup](../../plugins/onnx/README.md).
Install only the framework you need. Run Python frontend plugins through
`uv run --project plugins/pytorch --locked` (or `plugins/tensorflow` for
TensorFlow) so the resolved Python environment is used. See [frontend workflows](frontends.md)
and the individual framework READMEs for model input conventions.

## Backend developers

Use the source checkout for its plugin examples and conformance fixtures.

```sh
cargo build --locked --release --workspace
export PATH="$PWD/target/release:$PATH"
g0-ir capabilities rust
```

This also builds the included native backend binaries. Install the matching
Python environments above to execute generated PyTorch or TensorFlow models.
Core AI model creation and execution require macOS 27 and its compatible
Core AI environment (see [setup](../../plugins/coreai/README.md)). A native
nm_lib FFI session needs the matching external library and archive (see
[nm_lib setup](../../plugins/nm_lib/README.md)). The Rust backend generates
standard-library-only source. For native Metal on Apple Silicon, build the
[optional CubeCL plugin](../../plugins/cubecl/README.md) with its own Bazel module.

See the [plugin safety and discovery rules](backends.md#plugin-safety) before
adding an executable to `PATH`.
