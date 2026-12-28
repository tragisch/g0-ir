# G0-IR 0.6 implementation plan

**Status.** Backend P0 is implemented and verified on main on macOS ARM64
and Linux x86-64. The
[verification record](verification/backend-preparation.md) contains baseline,
characterization, regression and benchmark evidence. Release approval still
requires the accepted ONNX revision and cross-platform candidate checks. The
Linux ONNX version assertion is an open environment-dependent test failure.

## Release decision

Keep the existing 0.6.0 version change with the ONNX PR. Review and merge
that PR independently. Start Backend P0 from its accepted revision and record
the exact commit as the comparison baseline. Include the follow-up in 0.6
only if the checks below pass before the release candidate is frozen.
If the candidate is already frozen, the separation has no demonstrable use
or a compatibility check fails, defer Backend P0 to the start of 0.7.
Do not delay ONNX or issue a second 0.6.0 version bump.

Backend P0 concerns runtime plan preparation. Dynamik-P0 remains the existing
static protection suite. ONNX-P0 remains the interchange profile and tooling.
The [release roadmap](roadmap.md) schedules the optional plugins separately.

## Delivery A — ONNX candidate

| Scope | Existing requirements | Review before merge |
| --- | --- | --- |
| Static graph and backend protection | REQ-DYN-001–004 | Compare JSON v1–4, opsets 1–5, capabilities, execution plans, allocation counts and standalone Rust with the recorded baseline. |
| Runtime v1 | REQ-DYN-005–007 | Bind repeated and unknown dimensions, reject inconsistent constraints, compare attention and runtime Reshape with concrete cases. |
| Optional interchange | REQ-ONNX-001–007 | Exercise import and export against the [versioned matrix](../plugins/onnx/README.md), including external weights, typed ports, invalid files and the core build without Python. |
| Runtime v2 | Forward Scan subset of REQ-DYN-009 and REQ-ONNX-008 and the [Scan contract](specifications/scan-program.md) | Verify explicit carry, empty and nonempty sequences, failure and retry. Record the pinned ONNX zero-length limitation separately. Keep general If and Loop open. |

Review the [local evidence](verification/onnx-dynamic-local.md) against the
candidate revision. Preserve unresolved cases as open. Local results alone
do not establish the cross-platform release gate.

## Delivery B — Backend P0

### 1. Characterize the current session

Start in `crates/g0-ir/tests/runtime_shapes.rs`. Reuse the imported attention
fixture and the existing 1,000-call retention test. Record output descriptors,
values, preparation counts and cache occupancy before changing production code.
Add the exact LRU and failure cases in [PREP](requirements/preparation.md).
Distinguish new guarantees from observed baseline behavior. Resolve any
pre-existing mismatch separately before the structural change.

### 2. Isolate preparation

Follow [DES-PREP-001](architecture/preparation.md) in
`crates/g0-ir/src/runtime/dynamic.rs`. Extract only the cache-miss work that
specializes the model and prepares the reference executor. Preserve existing
schedule, lifetime and weight resolver reuse. Keep validation, cache ownership,
output ordering and invocation in the session. Reuse existing execution and
memory plans. Review the diff against the characterization results.

### 3. Verify and publish evidence

Run the same focused suites before and after the extraction.

```sh
bazel test //crates/g0-ir:runtime_shapes_test //crates/g0-ir:execution_plan_test //crates/g0-ir:conformance_corpus_test //crates/g0-ir:backend_contract_test
cargo test --locked -p g0-ir --test runtime_shapes
```

Recheck the ONNX corpus, generated Rust, Scan retry and the
[static protection measurements](../benchmarks/results/dynamic-p0/README.md)
with identical inputs and build settings. Report preparation and warm execution
separately. Investigate regressions against the accepted baseline. No new
static allocations or per-call shape binding are permitted.

Bind the PREP IDs to the implementation and named tests, remove planned flags
only when justified and regenerate the traceability matrix with fresh evidence.
Run the [release candidate procedure](verification/release-candidate.md) on
the same clean revision on macOS ARM64 and Linux x86-64. Record revision,
platform, test results, benchmark artifacts and unresolved gaps. Revert or
defer the follow-up independently if it cannot meet the release decision.

## Boundaries

Keep the public Rust API, JSON v4, runtime envelopes v1/v2, opsets, capability
schema and plugin protocol unchanged. No GPU dependencies, runtime backend
selection, public executor trait or cross-process session protocol in 0.6.
A static CubeCL plugin can consume a concrete graph independently. Review
the need for a shared preparation interface when a second executor exists.
