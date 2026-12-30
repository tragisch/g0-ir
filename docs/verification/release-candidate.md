# Release candidate procedure

Use the same clean Git revision on native macOS ARM64 and Linux x86-64.
The [verification matrix](traceability.md) documents the standard
requirement configuration. The release gate additionally requires the
minimum compiler, optional runtimes, package and mutation evidence. Requirements
explicitly marked `Planned: true` remain in the matrix and outside the release
scope until implementation is approved. Every other active requirement in scope
must meet its acceptance criteria.

## Candidate checks

Install the pinned tools and Rust 1.85.0 as described in
[CONTRIBUTING](../../.github/CONTRIBUTING.md). On both native platforms provision the pinned ONNX environment and run:

```sh
uv venv plugins/onnx/.venv --python 3.14.7
uv pip install --python plugins/onnx/.venv/bin/python -r plugins/onnx/requirements-p0.txt
cargo fmt --all --check
cargo clippy --locked --workspace --all-targets -- -D warnings
cargo test --locked --workspace --all-targets
tools/testing/buildifier.sh check
bazel run --lockfile_mode=error //tools/testing:unit_tests
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-cargo
diff -u docs/verification/traceability.md target/mantra/traceability.md
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-release --onnx
bazel run --lockfile_mode=error //benchmarks:smoke
```

Save each `target/mantra` directory before the next run. On an equipped macOS
host add `--cubecl`, `--local-backends` and `--nm-lib-archive` to the release pilot using the
[native test guide](../native-tests.md#optional-environments). Run cross-framework
tests when evaluating runtime or numerical changes. Use paired benchmarks for
informative performance comparisons. Benchmark smoke validates outputs and
the measurement protocol; release acceptance uses functional and architectural
requirements.

Run the full mutation catalog on native Linux:

```sh
bazel run --lockfile_mode=error //tools/testing:mutations
```

## Combine evidence

The [candidate workflow](../../.github/workflows/release-candidate.yml)
runs the two native configurations, the optional macOS backends and the
mutation suite. Provision a macOS ARM64 runner labelled `g0-ir-backends`
with `G0_IR_NM_LIB_DIR`, `G0_IR_NM_LIB_ARCHIVE`, native Metal, the compatible SDK and
locked plugin environments.

To assemble saved results manually, set `MUTATION_RUN` to the completed
`target/mutations/<run>` directory:

```sh
bazel run --lockfile_mode=error //tools/mantra:report -- --candidate target/mac target/linux target/backends
bazel run --lockfile_mode=error //tools/release:publication -- --candidate --native --mutations "$MUTATION_RUN" \
    --output target/G0-IR-evidence.tar.gz target/mac target/linux target/backends
```

Require matching revisions, sealed manifests, identical archive checksums,
complete native and optional runtime acceptance and all mutations detected.
Only REQ-REL-006 awaits publication within the release scope. The output path must be new.

The archive contains the committed source and results. Open
`G0-IR/target/verification/overview.md` after extraction.

## Independently reproduce a candidate

Transfer the verified `candidate/` directory and the SHA-256 checksum block
from the candidate report to a machine with a POSIX shell, linker and both
Rust compilers. Save the block as `SHA256SUMS` outside the directory:

```sh
cd candidate
shasum -a 256 -c ../SHA256SUMS && sh reproduce.sh
```

On Linux use `sha256sum -c ../SHA256SUMS`. Both consumers run offline from the
frozen local registry with a fresh Cargo cache on Rust 1.85.0 and 1.99.1.
The second consumer uses [independent numerical expectations](../../tools/release/independent.rs).

## After publication

G0-IR depends on the independently published
[vex-format 0.1.0](https://crates.io/crates/vex-format/0.1.0).
Before publishing G0-IR, verify the registry resolution and run
`cargo publish --locked --dry-run -p g0-ir`.

After publication, run `sh reproduce.sh --published` from the saved candidate
and collect `--check-published` Mantra evidence from the exact release commit.
Require REQ-REL-006 to be verified, matching archive checksums and a successful
docs.rs build.
