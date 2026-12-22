# Dynamic-computation P0 baseline

Apple M3, macOS 27.3 arm64, 2026-12-22. The existing full benchmark completed
13 workloads, five rounds, 50 warmup calls and 500 samples per round. Raw
measurements and compiler flags are in `macos-arm64-baseline.json`.

Command: `plugins/pytorch/.venv/bin/python benchmarks/run.py --output /private/tmp/g0-dyn-p0-macos-baseline.json`.
The report identifies revision `7d8cf1d66a6a353a96a60f988d2537125b842d98`. At the
measurement, unrelated tracked Rust edits in the worktree were documentation
comments only (verified with the zero-context Git diff). The ONNX plugin is
external to the Rust benchmark. The measurement is the pre-runtime-dynamic
baseline. The runner records allocation counts and allocated bytes per measured
call in each Rust mode.

Intel N150, Linux x86-64, 2026-12-22: the same thirteen-workload benchmark
completed with identical round, warmup and sample counts. The raw report is
`linux-x86-64-baseline.json`. The local published checkout on the Linux host
was at `ae90c4ff9a1a4a708c85a71ce5decd2d3b1eee18`; comparison to the macOS
revision shows only Rust documentation comments and a crate-description
change in the benchmark/core/build inputs. The Linux benchmark therefore
uses the same executable source, but the revision IDs differ. The isolated
checkout used `build --jobs=2` and added `-Clink-arg=-fuse-ld=bfd` to both
Bazel Rust host and target flags because system `ld.lld` was unavailable.
Future Linux comparisons must use the same linker configuration.

The structural fixture `crates/g0-ir/tests/fixtures/static-baseline.txt`
captures the canonical optimized/unoptimized graphs, execution order, memory
slots, lifetimes and budgets for all 40 conformance cases, plus state steps.
Use the named `static_graph_and_plan_match_dynamic_p0_baseline` test to compare
future changes. Post-change paired measurements and allocation comparisons
remain required for each dynamic stage.

## Runtime-shape stage

The post-change Mac and Linux measurements use the same thirteen workloads,
five rounds, 50 warmup calls and 500 samples. The runtime changes were
uncommitted, so the recorded revision identifies the checkout base.
Linux received only a patch containing the Core and build changes
(SHA-256 `b1d79a4f3a805c81292d1c6e40b41f3b70b3287feccc67778b0d754ed437c241`)
in the existing isolated checkout. The baseline revision and linker flags
remain as documented above.

The `*-post-runtime.json` reports are the first before/after comparisons.
The `*-paired-runtime.json` reports alternate baseline and candidate
executions in the same run using the existing benchmark runner. Across all
130 paired workload/mode/round comparisons per platform, the number of
allocations and allocated bytes exactly matches the baseline.

The initial macOS raw timing comparison was affected by a broad slowdown
also present in generated standalone Rust. The paired run and targeted
`macos-arm64-paired-runtime-recheck.json` did not reproduce the elevated
Reference p95 for deep MLP or p50 for the 1024×1024 matrix-vector case.
On Linux, the paired runner initially indicated a regression for the
256-element delay step. Its previous Reference executable used the Bazel
benchmark target while the candidate Reference was linked alongside the
direct schedule. A targeted nine-round check with equally built executables
(`linux-x86-64-same-build-delay-recheck.json`) measured −7.4% p50 and
−8.7% p95. The equally built thirteen-workload check
(`linux-x86-64-same-build-paired.json`) also measures preparation per
round. The same equally built comparison on macOS is
`macos-arm64-same-build-paired.json`. Across both platforms no workload
exceeded the proposed regression threshold in those checks (5% plus 50 ns
for execution, or 1 µs for preparation), and allocation counts and bytes
matched in every round.

The equally built comparison is reproducible with
`same-build-paired.py <checkout> <baseline-benchmark> <candidate-benchmark> <output>`
using the benchmark Python environment and the same Bazel flags for both
executables. It uses the original workload generator and measurement
protocol and retains all preparation and execution samples.

## Release acceptance

The static profile fixture `crates/g0-ir/tests/fixtures/static-profile-baseline.json`
was captured from the pre-dynamic macOS source revision recorded above with
Rust 1.99.1 and the full CLI workspace. It records five backend profiles,
both optimization-mode case decisions for all 40 corpus cases, emitted Rust
source hashes for accepted cases and original example file hashes.

The native fixtures `static-allocations-macos-arm64.txt` and
`static-allocations-linux-x86_64.txt` were generated from the respective P0
source revisions above with the same warm-corpus allocation test, retaining
three measurements per case and optimization mode. External weight packages
are staged under isolated paths of exactly 512 bytes so pathname allocation
costs are identical across the baseline checkout, candidate, Cargo package
and Bazel runfiles. They compare the calling thread's allocation counts and
bytes. The paired benchmark evidence covers
process-wide allocation counts and generated Rust execution. The release
checker validates the recorded measurement inventories, sample counts,
allocation equality and Scan-stage standalone source hashes.
