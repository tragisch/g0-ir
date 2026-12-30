# Native Core AI verification

The optional native runtime is built and tested on Apple Silicon with macOS
27 and the matching Xcode SDK. The portable Rust emitter and core remain
independent of Swift and Apple runtime dependencies.

From the repository root:

```sh
bazel test -c opt --lockfile_mode=error \
  --test_env=G0_IR_BACKEND_ROOT="$PWD" \
  //plugins/coreai:native_runtime_test \
  //plugins/coreai:coreai_unit_test //plugins/coreai:coreai_conformance_test
```

The native test authors the fixture models with the existing Python tooling,
then uses the native executable and Swift session API. It exercises all 29
accepted and 11 rejected cases of the current conformance corpus, explicit
float16/bfloat16, Gather, external FP32 weights, optimization modes, concrete
attention bindings, runner errors and typed output. A prepared session
executes 1,000 alternating inputs and 32 concurrent requests and checks
independent outputs and sessions, logical buffer reuse, validation retry and
teardown. At the package-internal invocation boundary the test supplies a
missing input to the actual Core AI inference function after the session has
validated and written a valid input. Core AI throws `Missing value` for
`input`. The next call on the same session succeeds with the original
golden output. The failure preserves preparation/allocation counts, owned
bytes and successful-call count. Clean release checks remain open.

For fresh Mantra native evidence, use `--coreai-native`. Optionally supply
a current, measured [benchmark artifact](../benchmarks/README.md) with
`--coreai-benchmark-evidence=/absolute/path/to/comparison-run`. Omitted native
and benchmark checks are recorded as skipped. The collector checks source,
binary and fixture hashes and raw sample counts and statistics before
accepting the comparative results.

## Dynamic dimensions (2026-12-30)

`native_runtime_test` also authors the ONNX and torch.onnx.export dynamic
transformers and the runtime attention graph with dynamic dimensions. One
runner process per model and policy (`auto`, `gpu`) serves (B, S) = (1, 3),
(4, 7), (2, 1), (1, 3) with a wrong rank and a wrong fixed extent between them;
each result matches the reference executor within `1e-5 + 1e-5·|x|`, and the
repeated binding is bit-identical. The Swift session test checks one
preparation, storage per binding (owned bytes of the current binding,
allocations only when the binding changes) and close. Inputs that disagree on a
runtime dimension are rejected by the signature; without the signature, Core AI
accepted one such binding and aborted the process in MPSGraph on another. The
CPU-only policy is refused for dynamic models after it produced wrong extents
for a batched MatMul in the transformer (isolated MatMuls were correct).

## Portable Linux check

On ubuntux86 (Linux 6.14, x86-64, Rust 1.99.1, Bazel 9.3.3), the current
source snapshot was transferred into a separate temporary directory with
explicit authorization. Source hashes for the Swift session, tensor module
and both involved BUILD files matched the local working copy. Five focused
Bazel targets passed (core execution plan, runtime shapes, backend contract,
Core AI unit and Core AI conformance). Cargo passed the 11 portable Core AI
cases as well. A direct native runner build yielded the expected incompatible
macOS/ARM64 platform constraints. The host needed its previously documented
bfd linker selection. The final Linux log is archived under `integrated-20261222-v3/`. This establishes portable behavior on the current working source
snapshot. The final clean release revision remains a separate verification.

## Integrated comparison on Apple M3

The initial integrated run (v2) on macOS 27.3 (26C60) used four rotating rounds of
100 measured warm calls per case, eight fixtures and eight execution paths.
All 25,600 warm samples (28,416 calls including first calls and warmup)
passed the original numerical tolerance. The largest absolute deviation was
1.91e-6 on concrete attention. The same trained dense and synthetic four-layer
MLP weights from the prototype were preserved. Current G0-IR emitters and the
integrated CubeCL backend executed equivalent graphs. The primary metric is
warm host-to-host time including input update and an independent output copy.

| Workload | Native CPU p50 / p95 (µs) | Integrated CubeCL p50 / p95 (µs) | Generated Rust p50 / p95 (µs) | Native p95 goal (µs) |
| --- | ---: | ---: | ---: | ---: |
| Dense, batch 1 | 20.3 / 22.8 | 280.2 / 571.3 | 12.8 / 32.8 | 30 |
| Dense, batch 32 | 26.9 / 29.3 | 325.9 / 467.1 | 369.9 / 632.6 | 45 |
| Dense, batch 128 | 51.8 / 54.9 | 332.3 / 584.3 | 440.1 / 800.1 | 100 |
| Dense, batch 256 | 79.0 / 82.1 | 384.0 / 747.9 | 893.0 / 1080.3 | 150 |
| Four-layer MLP, batch 128 | 226.9 / 230.3 | 685.0 / 1811.2 | 3998.1 / 5326.1 | 350 |
| Attention, B=1 S=3 | 21.1 / 23.3 | 282.4 / 545.0 | 0.25 / 0.42 | — |
| Attention, B=2 S=1 | 20.5 / 22.6 | 272.1 / 444.2 | 0.17 / 0.42 | — |
| Attention, B=4 S=7 | 19.3 / 23.6 | 266.8 / 482.6 | 0.88 / 2.42 | — |

The planned p95 targets and the 5× improvement over Python automatic
specialization for batches 32–256 were attained in the v2 paired run.
For batch 256 the original Python p50/p95 was 1316.0/1502.7 µs. Native
CPU-only used 79.0/82.1 µs. The four-layer model used 226.9/230.3 µs versus
1186.1/1664.8 µs with Python auto. Native CPU-only is the tested performance
recommendation for these models. Auto remains the API default.

A separate six-order control repeated the initial native executable as both
baseline and identical control and the final executable as candidate. It
observed substantially different p95 values even for the identical binaries
(dense batch 1 median process p95 55.0 versus 24.1 µs, MLP 770.7 versus
470.9 µs). The candidate MLP process p95 also varied widely. This control
cannot isolate the latency effect of removing the transient input-name set
construction. The final paired comparison is a record of the measured host
conditions and the targets will need review under repeatable release conditions.

A fresh four-round comparison (v3) after the recovery test change also passed
all 25,600 warm samples. All backends ran substantially slower under the
observed host conditions. Native CPU p50/p95 in microseconds was 44.0/104.2,
78.8/245.7, 87.6/496.8, 156.7/1726.7 and 608.7/2309.3 for the five dense/MLP
workloads in the table order. The v3 p95 measurements exceeded the review
targets, so the release performance gate requires a repeatable comparison.
A six-order control with the source-identical v2 executable rebuilt locally
and the v3 executable produced median process p50/p95 of 21.04/24.48 versus
21.26/23.90 µs (dense batch 1), 93.49/101.90 versus 93.26/99.06 µs (dense
batch 256), and 357.21/619.71 versus 363.10/574.33 µs (MLP). An identical
baseline control yielded 21.65/31.69, 94.22/101.67 and 359.31/574.38 µs.
These observations show no meaningful latency regression in the tested cases.
Raw paired runs and the control script are archived in v3 `paired-control/`.

Separate profiler logs for the equivalent dense FP32 model show BNNS with
CPU-only and MPSGraph with auto, GPU and ANE preferences. The diagnostic uses
the Python bindings and confirms call labels for those specialization settings.
The native runner reports requested policy and fallback semantics. Actual
native hardware placement beyond the explicit CPU restriction awaits direct
runtime evidence.

The raw benchmark runs, source/binary hashes, prototype archive, profiler
events and controls are preserved in local `evidence/coreai/`, runs
`integrated-20261222-v2/` and `integrated-20261222-v3/`. The underlying `main` revision was `75f4f00` and the
working tree included the native implementation. Repeat on the accepted
clean release revision before publication.

## Mantra acceptance

The full local configuration passed 31 Bazel targets (412 passing cases,
one skipped case), the Cargo inventory comparison and 55 Python cases.
The first import needed two architecture records marked for manual design
review. After this metadata correction, the unchanged test results were
replayed through the Mantra collector, with fresh native Core AI checks and
current Linux and benchmark artifact validation. All previously linked test
source hashes were checked against the captured results. The accepted report
and raw test data are preserved under `integrated-20261222-v3/mantra-full/`.

| Requirement | Local acceptance |
| --- | --- |
| REQ-COREAI-005 | Verified, native build and portable Linux evidence |
| REQ-COREAI-006 | Verified, native corpus and typed model tests |
| REQ-COREAI-007 | Verified, native resource tests and recovery from an actual Core AI missing-value error on the same prepared session |
| REQ-COREAI-008 | Verified, specialization and comparative evidence |
| REQ-COREAI-009 | Verified, 256 process series and source/binary/fixture hashes |

The clean release candidate review remains a later release gate.

[Requirements](../../../docs/requirements/backends.md#req-coreai-005-expose-an-optional-native-runtime) ·
[Architecture](../../../docs/architecture/backends.md#des-coreai-003-prepared-native-inference) ·
[Optimization plan](../../../docs/release-0.7-coreai.md)
