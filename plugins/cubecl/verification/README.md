# CubeCL release verification

The optional Metal module runs on native macOS ARM64. Its conformance corpus,
session, CLI, kernel and resource tests run independently of the portable core.
Linux verifies the core without Metal.

From `plugins/cubecl`:

```sh
bazel test -c opt --lockfile_mode=error //:profile_test //:metal_smoke_test //:session_test //:scan_test
cargo test --locked --release
```

From the repository root:

```sh
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-release --cubecl
```

Omit `--cubecl` on Linux. For optional macOS backends add
`--local-backends --nm-lib-archive /path/to/libnm_api_static.a` and set `NM_LIB_DIR`.

The pilot collects current test results and checks numerical agreement and
resource accounting with fresh [benchmark workloads](../benchmarks/README.md).
Mantra results are generated under `target/mantra/`. Keep reviewed reports,
raw timings and paired comparisons in the internal `evidence/cubecl/` archive.

[Standard traceability](../../../docs/verification/traceability.md) ·
[Capability matrix](../../../docs/guides/capabilities.md) ·
[Corpus evidence](../../../docs/verification/backend-conformance.md) ·
[Dependency licenses](../dependency-licenses.csv).
