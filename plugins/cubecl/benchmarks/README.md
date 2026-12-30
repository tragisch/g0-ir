# CubeCL developer benchmarks

Measure identical workloads on the intended device. The native runner checks
each output against ReferenceExecutor and reports setup, first call, warm
execution, transfers and logical resource counts. Timings are device-specific.

From `plugins/cubecl`:

```sh
bazel build -c opt --lockfile_mode=error //:g0-ir-cubecl-bench
./bazel-bin/g0-ir-cubecl-bench 128x512x256 auto 0
./bazel-bin/g0-ir-cubecl-bench mlp auto 0
./bazel-bin/g0-ir-cubecl-bench attention auto 0 ../../crates/g0-ir/tests/fixtures/runtime-attention.json
```

Use `unfused1/4/8`, `fused1/4/8` or `fresh1` for alternative execution
strategies, and `-profile` or `-resident` for diagnostics. Each process runs
one first call, ten warmups and 100 measured calls. The isolated cubek probe
can be built with its own locked Cargo manifest.

Store comparative raw samples, trained fixtures and analyses in the local
ignored `evidence/cubecl/` archive. The release pilot executes fresh synthetic
dense, MLP and concrete attention workloads and records its results there.
