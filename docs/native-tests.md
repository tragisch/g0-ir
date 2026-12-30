# Native Rust tests

Run `bazel test //...` for the default suite. To collect individual libtest
results and compare identities with Cargo discovery, run:

```sh
bazel run --lockfile_mode=error //tools/testing:native_tests -- --check-cargo
```

The runner forces fresh test executions and writes
`target/native-tests.json` with the revision, host, target and fully qualified
test name. A nonzero exit status or nonempty `errors` array invalidates the run.
Skipped cases retain their reason. Optional runtime tests that return early
must print `skipping: <reason>` on a separate line.

The inventory includes one Bazel-only generated MLP golden test. Tests that
compile generated Rust code receive the registered compiler and its libraries
as runfiles.

## Linux x86-64 verification

On a native Linux x86-64 host, install Bazelisk as `bazel`, rustup with the
pinned toolchain, a C/C++ toolchain, Python 3 and uv. Run
`tools/testing/verify-linux.sh` from a clean checkout.

The script provisions PyTorch and TensorFlow, runs the Cargo and
cross-framework tests, smoke benchmarks and Mantra inventory comparison.
Review `target/native-tests.json`, `target/benchmarks.json` and `target/mantra/`.
Benchmark smoke checks numerical results and measurement protocol. Timing
measurements are informative for the host.

## Optional environments

On macOS 27 with the [Core AI](../plugins/coreai/README.md),
[PyTorch](../plugins/pytorch/README.md) and
[TensorFlow](../plugins/tensorflow/README.md) environments installed:

```sh
bazel run --lockfile_mode=error //tools/testing:native_tests -- --local-backends --check-cargo
```

For `tools/mantra:pilot -- --local-backends`, also install the pinned
[ONNX test environment](../plugins/onnx/README.md#reproduce-the-corpus).
The ONNX tests can run independently on macOS and Linux with
`tools/mantra:pilot -- --check-release --onnx`, using the pinned environment
without requiring Core AI or the other optional runtime environments.

On macOS 27 ARM64, add `--coreai-native` to the Mantra pilot for the optional
Swift session and runner tests. Attach an existing matching comparative
artifact with `--coreai-benchmark-evidence=/absolute/path/to/comparison-run`.
See [native Core AI verification](../plugins/coreai/verification/README.md).

Set `NM_LIB_DIR` to an external nm_lib source directory to include its
profile comparison. The manual [FFI tests](../plugins/nm_lib/README.md)
also require a host-compatible static archive:

```sh
NM_LIB_DIR="/path/to/app/nm_lib" bazel run --lockfile_mode=error //tools/testing:native_tests -- \
    --local-backends --check-cargo \
    --nm-lib-archive /absolute/path/to/libnm_api_static.a
```

The runner exposes the archive through a temporary Bazel repository and
enables Cargo's corresponding FFI discovery. Default CI requires neither
the external Python environments nor an nm_lib archive.
