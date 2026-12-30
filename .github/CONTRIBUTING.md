# Contributing to G0-IR

Contributions to code, documentation, tests and examples are welcome. All
participants are expected to follow the [code of conduct](CODE_OF_CONDUCT.md).

## How to contribute

1. For a bug, open an issue with a minimal reproduction. For a larger change,
   discuss the proposed behavior in an issue before starting work. Small
   documentation fixes can go directly to a pull request.
2. Fork the repository, clone your fork and create a branch from `main`.
3. Make a focused change and run the checks relevant to it. Add tests for
   behavior changes and regressions; explain any checks you could not run.
4. Push your branch to your fork and open a pull request against `main`.
   Describe the change, link the issue if there is one, and report your checks.
5. Respond to review feedback. A maintainer reviews and merges accepted changes;
   contributors do not need write access to this repository.

The commands below describe the development and verification environment.
Start with checks relevant to your change; CI runs the standard checks on pull
requests. Optional backend and release checks require additional environments
and are not expected for every contribution. Maintainers can help determine
which evidence a change needs.

## Development environment

Use a source checkout on macOS ARM64 or GNU/Linux x86-64. Install rustup,
Bazelisk (available as `bazel`), a system C/C++ toolchain and linker
(Xcode command line tools on macOS, build-essential on Ubuntu).
The checkout pins Rust 1.99.1 and Bazel 9.3.3. G0-IR and its published first-party dependency vex-format target Rust
1.85.0 as their minimum supported compiler.

From the checkout root:

```sh
rustup toolchain install 1.99.1 --profile minimal --component rustfmt,clippy
rustup toolchain install 1.85.0 --profile minimal
cargo build --locked --workspace
cargo test --locked --workspace --all-targets
cargo fmt --check
cargo clippy --locked --workspace --all-targets -- -D warnings
bazel test --lockfile_mode=error //...
tools/testing/buildifier.sh check
bazel run --lockfile_mode=error //tools/testing:unit_tests
```

The default tests exercise the portable core and plugins without requiring
ML runtimes.
Follow the [quickstart](../docs/guides/quickstart.md) for a CLI smoke test.

## Optional backend verification

Use uv to provision the locked runtime environments when changing a
framework importer or backend. Follow the individual installation guides:

- [PyTorch](../plugins/pytorch/README.md), Python 3.14.
- [TensorFlow](../plugins/tensorflow/README.md), Python 3.12.
- [Core AI](../plugins/coreai/README.md), macOS 27 and Python 3.13.
- [nm_lib](../plugins/nm_lib/README.md), an external source checkout and
  host-compatible static C API archive for FFI execution.

```sh
uv sync --locked --project plugins/pytorch --python 3.14
uv sync --locked --project plugins/tensorflow --python 3.12
G0_IR_REQUIRE_BACKENDS=1 plugins/tensorflow/.venv/bin/python -m unittest discover -s tools/testing/conformance/cross_framework -v
```

On an equipped macOS host, also sync Core AI:

```sh
uv sync --locked --project plugins/coreai --python 3.13
NM_LIB_DIR=/path/to/nm_lib bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-cargo --local-backends --nm-lib-archive /absolute/path/to/libnm_api_static.a
```

The archive and checkout are supplied by the contributor. See
[native test instructions](../docs/native-tests.md) for other combinations
and the distinction between passed and skipped runtime tests.

## Changes and compatibility

Keep changes focused. Describe the affected contract, add or update tests
when behavior changes and include a reproduction for regressions.
Review the [design](../docs/specifications/graph.md), [operation contracts](../docs/specifications/operations.md)
and [plugin protocol](../docs/specifications/plugin-protocol.md).

When adding or changing an operation, update its contract and opset,
validation, type and shape inference, serialization and schema, reference
execution and applicable emitters. Extend the shared conformance corpus and
declare backend capabilities only when supported. Test acceptance and
rejection and evaluate numerical results against the reference executor.
Keep earlier valid opsets and documented wire versions compatible.
Follow the [versioning rules](../docs/specifications/versioning.md#versioning--stability) and
record intentional API changes in [CHANGELOG.md](../docs/CHANGELOG.md).

Update requirement and test markers together when changing a verified
contract. Follow the [requirements conventions](../docs/requirements/README.md).
For a committed revision, collect the complete native inventory and verify
the generated matrix:

```sh
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-cargo
diff -u docs/verification/traceability.md target/mantra/traceability.md
bazel run --lockfile_mode=error //tools/mantra:report -- --release target/mantra
```

Review intentional matrix changes, including every renamed or added
test identity, before updating the tracked matrix. Include relevant
verification results with the proposed change. See the
[verification guide](../docs/verification/README.md).

## Benchmark evidence

Use the [benchmark runner](../benchmarks/README.md) when changing execution,
optimization or resource management. Compare equivalent workloads on the same
hardware. Retain measurement conditions and raw results with the development
evidence. User guides document supported behavior and usage.

## Release preparation

Follow the [release candidate procedure](../docs/verification/release-candidate.md)
and [candidate workflow](../.github/workflows/release-candidate.yml) for native
platform, runtime, package and mutation verification. G0-IR uses the
independently published vex-format 0.1.0, pinned in Cargo and Bazel.

## Reporting problems

Include the G0-IR revision or version, platform, compiler, backend and
a minimal graph or command to reproduce the problem. Remove credentials
and private model data from shared artifacts. For vulnerability reports,
follow the [security policy](SECURITY.md).
