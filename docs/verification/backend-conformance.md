# Backend conformance evidence

## Corpus results

Counts refer to graphs, including each graph only once across optimization modes.
The execution columns distinguish the standard Bazel run from a full local run
on macOS arm64 with the optional runtimes. See the [verification matrix](traceability.md)
for the status of each designated test.

| Backend | Accepted | Rejected | Executed by default | Executed locally | Scope |
| --- | ---: | ---: | ---: | ---: | --- |
| Reference | 40 | 0 | 40 | 40 | Includes eight steps at depths 1 and 3 |
| Rust | 38 | 2 | 38 | 38 | Both modes, including state. No half precision |
| PyTorch | 37 | 3 | 0 | 37 | Rejects `delay_one`, `delay_three`, `packed_int8` |
| [TensorFlow](../../plugins/tensorflow/README.md) | 23 | 17 | 0 | 23 | CPU inference, SavedModel reload and reimport |
| Core AI | 31 | 9 | 0 | 31 | Seven profile and two role rejections. Compare single outputs with 1e-4 relative tolerance |
| nm_lib | 24 | 16 | 0 | 24 | Manifest split, real FFI session and flat float32 outputs |
| [CubeCL](../../plugins/cubecl/README.md) | 8 | 32 | 0 | 8 | Native Metal ARM64, static FP32, separate Bazel module |

Full local verification requires the Core AI, PyTorch and TensorFlow environments and the nm_lib archive.
CubeCL uses the explicit `--cubecl` option of the Mantra pilot and the [release evidence](../../plugins/cubecl/verification/README.md).
Use `G0_IR_REQUIRE_BACKENDS=1 cargo test --workspace --all-targets` and
`cargo test -p g0-ir-nm_lib --features ffi`. Bazel compiles and executes the emitted Rust
in both optimization modes using the registered Rust toolchain. The default
sandbox checks plugin profiles without the external Python environments.

These are the expected corpus splits and execution configurations. See the [verification matrix](traceability.md) for recorded test results.
