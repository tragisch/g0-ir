# Core AI backend optimization (0.7 A)

**Status.** Implemented and locally verified on macOS 27. Clean cross-platform
release review remains open. Original
estimate 10–15 developer days. The separate
[CubeCL delivery (0.7 B)](../plugins/cubecl/verification/README.md) is verified on main.

[Roadmap](roadmap.md) · [Requirements](requirements/backends.md#req-coreai-005-expose-an-optional-native-runtime) · [Design](architecture/backends.md#des-coreai-003-prepared-native-inference)

## Objective and release sequence

Make existing Core AI models efficient for repeated inference on Apple
Silicon while preserving the approved graph, weight and numerical contracts.
The 0.6 backend-preparation work is already verified on macOS and Linux.
Start from the accepted 0.6 revision. Both optional backends proceed in their
own plugin scope. Use verified CubeCL as a measured comparator for native
Core AI. Keep dynamic backend sessions in 0.8 and Burn import in 0.9. The 0.7 delivery order and release review apply to
both backends, with independently reviewable changes and evidence.

## Evidence and optimization priorities

The isolated 2026-12-22 evaluation on Apple M3, macOS 27.3 (26C60), Core AI
OS runtime, coreai-core 1.0.0b2 and CubeCL 0.11.4 used the existing trained
512-to-256 dense fixture (131,328 FP32 parameters). Native CPU-only writes
host inputs into a persistent NDArray and copies results into independent host
arrays. Four rotating process rounds of 100 warm observations per case.
Values are prototype measurements in microseconds.

| Batch | Core AI p50 / p95 | CubeCL p50 / p95 | Generated Rust p50 / p95 |
| --- | ---: | ---: | ---: |
| 1 | 17.5 / 20.9 | 251.7 / 334.1 | 12.9 / 13.9 |
| 32 | 28.9 / 30.8 | 311.8 / 475.6 | 371.0 / 402.2 |
| 128 | 65.5 / 71.0 | 443.8 / 509.2 | 519.0 / 704.9 |
| 256 | 110.5 / 119.7 | 313.0 / 680.3 | 890.2 / 985.5 |

A second model with four 512-to-512 dense layers (1,050,624 synthetic FP32
parameters, batch 128) achieved Core AI 254.9/276.0 µs, CubeCL
740.5/1425.0 µs and generated Rust 4420.9/5403.9 µs. CubeCL used a
specialized four-row/thread kernel. Tuned library GEMM remains a candidate.

| Finding | Decision |
| --- | --- |
| Batch 256 original Python/default p50 1299.9 µs, Python CPU-only 112.4 µs, native CPU-only with updated input 110.5 µs | Prioritize explicit specialization and native runtime. Measure changes independently on a paired baseline. |
| For the dense FP32 graph, profile events were BNNS with CPU-only and MPSGraph with default, GPU and Neural Engine preferences | Keep auto available. Select CPU-only explicitly, offer GPU/ANE preferences with fallback semantics and report actual runtime events when available. |
| Fresh native tensor via mutable view 161.8 µs, reused and updated input 110.5 µs at batch 256 | Prepare input storage once and write incoming host data directly. Avoid the per-element convenience initializer in the inference loop. |
| All 1,600 FP16 warm calls failed the original FP32 tolerance. Equivalent 1x1 Conv2D showed no CPU advantage. | Preserve FP32 behavior and the existing explicit dtype profile. Defer precision changes and alternative lowering until model-specific evidence warrants them. |

The prototype has 34,800 correct warm FP32 observations, including the
alternating-input check. The original fixtures, raw samples, scripts and
archive were preserved under `evidence/coreai/prototypes/` with a SHA-256
inventory. The integrated comparison uses these inputs and the current
emitters. Release evidence is collected by the integrated runtime on the
accepted revision. Apple's [specialization documentation](https://developer.apple.com/documentation/coreai/managing-model-specialization-and-caching)
defines CPU-only and compute unit preferences.

## Proposed architecture and entry points

```mermaid
flowchart LR
    G[Validated concrete G0-IR graph] --> E[Existing Rust Core AI emitter]
    W[Inline / GIRW weights] --> E
    E --> A[Existing Python authoring]
    A --> M[.aimodel]
    M --> S[Optional Swift prepared session]
    P[Explicit specialization options] --> S
    X[Repeated typed host inputs] --> B[Reusable NDArrays]
    B --> S
    S --> C[Core AI runtime]
    C --> Y[Owned typed outputs]
```

Keep `g0-ir coreai`, `g0-ir capabilities coreai`, `.aimodel` authoring,
`--weights`, `--no-optimize` and the Python runtime path available. Reuse
existing validation, capability/role constraints, weight resolution and
concrete shape specialization. Add a macOS-27-only Swift module inside the
Core AI plugin with a prepared session API and a standalone optional runner.
Publish the Swift API contract and runner usage with the implementation.
The proposed runner entry point is `g0-ir-coreai-run MODEL ENTRYPOINT
INPUTS.json --compute cpu`. Add a documented repeated-input mode that keeps
one process/session active and uses the existing named typed JSON encoding
(`shape`, `dtype`, `data`) with typed output shape and dtype. Define the
request/error framing before implementation. Keep the existing Python CLI
output shape compatible. Model descriptors define the input/output contract.
Reject wrong names, shape, dtype or lengths before filling buffers.

Native deployment runs the already authored model without Python. Model
creation continues to use the existing authoring toolchain. Keep Swift SDK
and runtime dependencies within optional macOS targets so the portable Rust
plugin emitter, core crates and Linux builds remain independent.
An in-process Rust/Swift bridge is a separate API/distribution decision if
requested by a concrete consumer. The optional module is the first native
library entry point and the runner provides reproducible integration tests.

The initial policy accepts `auto` (existing default), `cpu` (CPU-only),
`gpu` and `ane` (preferred compute units, possible fallback). Document
unavailable devices/options and errors. Select and load once per session.
Use CPU-only in the benchmark and documented performance example. Consider
it as a default for a specific model class after representative conformance and
performance evidence. A model's identity, specialization options and binding
must all be respected if plans are reused. Let Core AI manage its own
specialization cache. Keep ownership within the prepared session.

## Implementation stages and acceptance gates

Each stage is independently reviewable. The implementation and evidence go
into focused commits with Mantra links. Planned requirements await integrated
runtime evidence.

| Stage | Work | Verification / exit evidence |
| --- | --- | --- |
| **1. P0 Baseline (1–2 days)** | Freeze accepted 0.6 revision, corpus verdicts and native/Python model artifacts. Add reproducible benchmark fixtures and a common host-to-host timing harness. Pin Swift SDK/runtime, Core AI authoring and CubeCL comparison versions. | Existing `COREAI-001/002/004`, DYN and PREP tests pass before changes. 29 accepted / 11 rejected cases match the current 40-case corpus and profile. Model parameters and inputs byte-identical where possible. Record environment, first call and warm p50/p95/p99. |
| **2. P0 Native runtime (3–4 days)** | Optional Bazel-buildable Swift module and runner. Load model and inference function once. Map named ports to typed NDArrays using model descriptors. Support current float, integer-selector and bool-mask roles. Preserve Python runner. | `COREAI-005/006`: native SDK availability, installed runner invocation, accepted corpus including explicit half types, masks and Gather, correct output dtype/shape/order. Reject malformed and unsupported cases. Linux core and portable emitter build unchanged. |
| **3. P0 Prepared session (2–3 days)** | Allocate reusable inputs and write host data through direct mutable views, with stride-aware handling. Return independent typed results. Separate preparation and execution. Define serialization of calls within each session and deterministic close. | `COREAI-007`: 1,000 alternating distinct and zero inputs, hold an earlier output across later calls, independent sessions, correct retry after rejection and execution failure, bounded owned logical resources, no per-call model/function load and no per-call input allocation after preparation. |
| **4. P1 Specialization and placement (2–3 days)** | Explicit auto/CPU/GPU/ANE options, available-device checks and one specialization per session. Compare FP32 modes on trained dense, MLP and concrete ONNX attention. Record actual delegate evidence if available. Evaluate safe output backing reuse separately if material. | `COREAI-008`: explicit CPU-only, auto and available preferences, coherent errors and fallback diagnostics, numerical parity. Reproducible measurements decide recommendations and defaults. Unverified placement remains unknown. |
| **5. P1 Release and comparison (2–3 days)** | Benchmark native and current Python paths, generated Rust, the integrated CubeCL backend. Add user guide, examples, compatibility and resource evidence, bind Mantra records and run release gates. | `COREAI-009`: numerical conformance, reproducible p50/p95/p99 and startup evidence, all existing portable/native checks pass or explicit gap. Release review decides whether to approve native defaults and both 0.7 deliverables. |

## Performance and correctness acceptance

The prototype suggests the following engineering targets for the same M3
fixture and same-host paired runs. These are review targets for performance,
scoped to the measured host and numerical contracts.

| Workload | Target native CPU-only p95 | Reference probe p95 |
| --- | ---: | ---: |
| Trained dense, batch 1 | ≤ 30 µs | 20.9 µs |
| Batch 32 | ≤ 45 µs | 30.8 µs |
| Batch 128 | ≤ 100 µs | 71.0 µs |
| Batch 256 | ≤ 150 µs | 119.7 µs |
| Four-layer MLP, batch 128 | ≤ 350 µs | 276.0 µs |

Reproduce the original Python baseline and report native improvements on the
same host. Aim for ≥5× lower warm p95 for batches 32–256 versus that
baseline and investigate outliers with interleaved identical-baseline controls.
Use at least four rotating process rounds with 100 valid warm observations
per variant, 10 warmups and one first call per process. Report p50/p95/p99,
valid counts, errors, model/function load, specialization, first inference,
host input/output conversions, owned allocations and cache state. Keep model
preparation outside warm timings. Measure runner JSON/process startup separately
from native session latency. Test the updated-input path as primary,
prepopulated input as a separate diagnostic. Profile actual execution separately
from timed runs. Preferences alone do not establish device placement.

Compare every accepted typed corpus case at existing tolerances. Besides
dense and MLP, include the concretely specialized ONNX attention fixture
with the existing independent expected outputs at (B,S)=(1,3), (4,7), (2,1),
(1,3). Each binding selects a separate prepared concrete model in 0.7. If a
valid binding is unsupported by Core AI's current profile, record that
explicitly and preserve its rejection. Include representative convolution,
reductions, noncontiguous output, multiple named inputs and masks. Check
finite values and exact selector/boolean semantics and preserve the declared
dtype. Check missing/corrupt weights through existing preparation, compare
inline/external FP32 weights, and verify the existing one-output restriction
and input name mapping. Run the existing native Core AI suite plus new native
runner and session tests with required backends enabled. Re-run the core static
regression and preparation suites and the native test procedure on macOS and
Linux. Linux verifies the portable emitter, discovery and SDK-independent core.
Record each skipped native execution distinctly.

## Following releases

- **0.7 B CubeCL:** use the verified native Metal backend and its existing
  comparative fixtures, timing boundaries and conformance evidence.
- **0.8 Dynamic execution:** implement it for [CubeCL](plans/cubecl-dynamic.md). Evaluate
  session caching by concrete binding for Core AI afterwards. Use existing runtime binding/handoff semantics.
  Decide whether common backend preparation is justified by both
  implementations. Test A → B → A, bounded lifetime and failure recovery.
- **0.9 Burn:** verify imported trained models against native Burn with
  fusion, CubeCL, generated Rust and native Core AI. CPU-only / auto
  results remain separately identifiable.
- **Later:** model-specific layout/fusion, precision and Neural Engine
  optimization require their own accuracy/performance evidence. Schedule
  dynamic Core AI model mutation and additional shared backend abstractions
  once the concrete backend needs are established.

## Local implementation evidence

The implemented 0.7 A native runtime has a public Swift session, standalone
runner, corpus and resource tests, and reproducible integrated benchmarks.
See the [verification record](../plugins/coreai/verification/README.md) for
the final p50/p95 and control results. The v2 four-round run achieved all five review targets. The v3 run passed
all numerical comparisons but exceeded the p95 goals under slower host
conditions across the compared backends. The prepared session also passes recovery after an actual
Core AI execution error with unchanged owned resources. Matched release
revision verification remains a release review item.
