# Backend P0 verification

Local Apple Silicon implementation baseline: `ed157b1` on main. The ONNX
candidate branch remains independent at `3578031`. Re-run on the accepted
release revision after merging the ONNX candidate.

## Characterization and structural change

The new runtime shape tests ran before extracting the private preparation
function. Cargo passed 16 tests, and all four Bazel targets listed in the
[implementation plan](../release-0.6.md) passed before and after the extraction.

| Contract | Evidence |
| --- | --- |
| REQ-PREP-001 | Imported attention fixture, ordered typed outputs and successful preparation counts. External scalar weight test exercises the supplied resolver on two bindings and reuses the first. |
| REQ-PREP-002 | Exact LRU eviction after touching the oldest entry, distinct plans when only subsequent input shapes change, independent sessions, and the 1,000-call retention test. |
| REQ-PREP-003 | Full-cache conflicting symbols and failed broadcast specialization preserve counts and eviction order. A missing resolver fails executor construction before caching. A resolver error during execution retains the successfully prepared plan and allows retry. |

The construction failure is tested in an empty session because resolver
presence is fixed per session. This differs from a shape-specific failed
specialization, which is tested with a full cache. Source review confirms
that preparation uses the existing model topology, lifetimes and shared
resolver and occurs only on cache misses.

The production diff extracts the cache-miss work into `RuntimeSession::prepare`.
The static executor and its allocation paths are outside the changed code.

## Local validation

- Cargo runtime_shapes: 16/16 before and after.
- Bazel runtime_shapes, execution_plan, conformance_corpus and backend_contract:
  4/4 before and after, including static baseline and generated code checks.
- ONNX Python suite: 16/16, including 9 corpus models with 16 input cases,
  2 invalid inputs and 4 invalid external-data cases. The documented ONNX
  zero-length Scan limitation remains.

The local Mantra pilot with --check-cargo passed, with 31 native Bazel targets,
382 passed and 31 skipped native cases, and 175 active requirements. All three
PREP records are verified in the regenerated traceability matrix. Existing
partial and skipped contracts retain their prior counts.

## Static benchmark

The [raw paired run](../../benchmarks/results/backend-preparation/macos-arm64-paired-concurrent.json)
uses the existing same-build-paired.py runner, 13 workloads, 5 paired rounds,
50 warmups and 500 samples. Both binaries were built with Bazel opt,
target-cpu=native and cfg=g0_ir_benchmark. All 65 pairs agree in allocation
counts, allocated bytes and generated Rust source hashes.

The initial timing run overlapped other verification processes.
Median paired p95 ratio (candidate/baseline) was 0.977, with a workload
median of 1.569 for mv_1024_1024. This run establishes allocation and source
equivalence but is insufficient for a latency regression conclusion.

The [full repeat](../../benchmarks/results/backend-preparation/macos-arm64-paired.json)
ran after the local tests. All 65 pairs again matched allocation counts,
allocated bytes and generated Rust hashes. The median of paired p95 ratios
was 0.994 and the median preparation-time ratio was 1.179.
Preparation timings are short host measurements. Workload median p95 ratios
were 1.807 for tinymodel and 1.625 for mv_1024_1024.

A [targeted control](../../benchmarks/results/backend-preparation/macos-arm64-targeted-control.json)
alternated all six permutations of baseline, candidate and a second invocation
of the identical baseline binary. The same warmup and sampling protocol was used.

| Workload | Candidate/baseline median p95 ratio | Identical baseline/baseline median p95 ratio |
| --- | ---: | ---: |
| tinymodel | 0.973 | 0.961 |
| mv_1024_1024 | 0.890 | 0.990 |

The targeted run did not reproduce the elevated workload medians. Individual
identical-baseline p95 ratios ranged from 0.49 to 1.74, showing measurement
variability. Allocation and generated source comparisons remain exact.
There is no reproducible static latency regression in these local measurements.

## Native Linux x86-64 verification

Host ubuntux86, Intel N150, Ubuntu Linux 6.14.0-37-generic,
Rust 1.99.1 and Bazel 9.3.3. The isolated checkout used the exact
main baseline `ed157b15b2d42d6c5d1bf5030ec34d9cf3aefaa0`.
The characterization patch was applied before the baseline run and
the implementation patch only after the baseline checks and build.
The local and remote candidate file hashes agree:

| File | SHA-256 |
| --- | --- |
| crates/g0-ir/src/runtime/dynamic.rs | `0b91591d2c396e5e64f249ba67364623ca39020d53e03074ab36e69254c90b9d` |
| crates/g0-ir/tests/runtime_shapes.rs | `d1ff9102173ec31a041ced181da931747582b01c71cb803cd76146382a9863d0` |

| Check | Baseline | Candidate |
| --- | --- | --- |
| Cargo runtime_shapes | 16/16 | 16/16 |
| Focused Bazel suites | 4/4 | 4/4 |
| Native Mantra pilot, --check-cargo --platform-only | — | 31 targets, 382 passed, 31 skipped |
| PREP acceptance cases | — | 6/6 |
| ONNX unittest suite | — | 15/16 |
| Direct ONNX corpus, external-data checks and inventory | — | Passed |

The [Linux ONNX log](backend-preparation/linux-onnx.txt) records one failure
in the unchanged `test_p0_profile_corpus` version assertion. The installed
Linux PyTorch reports `2.14.1+cu130` and the test requires `2.14.1` exactly.
This assertion is independent of the G0-IR runtime and unchanged from the
baseline. No version string was modified. The [direct corpus run](backend-preparation/linux-onnx-corpus-direct.txt)
invoked generate, verify and verify_external_data and compared the
full generated inventory with the checked-in inventory. All nine models,
16 input cases, two invalid inputs and four malformed external-data cases
passed and the recorded inventory was identical. The unmodified unittest
suite therefore still has one environment-dependent failure.

The [Linux platform record](backend-preparation/linux-platform.json)
identifies a dirty candidate based on ed157b1, including local linker and
parallelism settings (bfd and two build jobs, as in previous Linux runs).
The full [Linux test evidence](backend-preparation/linux-test-runs.json)
and [macOS test evidence](backend-preparation/macos-test-runs.json)
contain the six successful PREP cases with matching source hashes.
The [Linux native results](backend-preparation/linux-native-tests.json)
and [macOS native results](backend-preparation/macos-native-tests.json)
record the native target outcomes. The Linux targeted before/after
[Cargo](backend-preparation/linux-cargo-before.txt) and
[Bazel](backend-preparation/linux-bazel-before.txt) logs are paired with
[Cargo after](backend-preparation/linux-cargo-after.txt) and
[Bazel after](backend-preparation/linux-bazel-after.txt).

### Linux static performance

The [full Linux paired measurement](../../benchmarks/results/backend-preparation/linux-x86-64-paired.json)
used the same 13 workloads and protocol (5 rounds, 50 warmup, 500 samples),
native CPU optimization and bfd linker for both binaries. All 65 comparisons
matched allocation counts, allocated bytes and generated Rust source hashes.
The median paired p95 ratio was 1.003 and the median preparation-time ratio
was 0.984. Two workload median p95 ratios were elevated (deep_mlp 1.126
and mv_512_1024 1.068).

The [targeted Linux control](../../benchmarks/results/backend-preparation/linux-x86-64-targeted-control.json)
alternated all six permutations of baseline, candidate and a second invocation
of the identical baseline binary.

| Workload | Candidate/baseline median p95 ratio | Identical baseline/baseline median p95 ratio |
| --- | ---: | ---: |
| deep_mlp | 0.964 | 0.994 |
| mv_512_1024 | 0.988 | 0.993 |

All allocation and generated source comparisons remain exact. The elevated
median p95 values did not reproduce. Neither host showed a reproducible
static latency regression in the measured workloads.

## Release gate

Backend P0 has passed its native characterization, regression and Mantra
acceptance checks on both platforms. The full ONNX unittest suite on Linux
has the version assertion failure documented above. The release procedure
must still be run against the accepted ONNX revision on clean checkouts
of both platforms, including the minimum compiler, optional backends,
package and mutation evidence. This evidence is scoped to Backend P0.
