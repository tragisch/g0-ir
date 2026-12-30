# Requirements verification

The [traceability matrix](traceability.md) links each requirement to its
product goal, design, implementation, acceptance tests and result.
Use the [requirements guide](../requirements/README.md) for authoring rules,
the [contract review](review.md) for evidence boundaries, and
[compatibility](compatibility.md) for supported version transitions.

## Release readiness and skipped requirements

The checked-in [standard traceability matrix](traceability.md) records 215
requirements, of which 128 are verified, 66 skipped, 2 partial
and 19 explicitly planned and uncovered. These are
standard-configuration results, not the release gate or a live test report.

| Skipped or partial requirements | Count | Required release evidence |
| --- | ---: | --- |
| REQ-BLD-001, REQ-BLD-003 | 2 | Pinned host tools and independent native test discovery |
| REQ-REL-001–003, REQ-REL-005 | 4 | Independent consumers, package contents, dependency checks and approved distribution |
| REQ-COREAI-004–009, REQ-COREAI-011 | 7 | Core AI runtime on native macOS, including the native Swift session and dynamic sessions (`--coreai-native`) |
| REQ-NMLIB-003, REQ-NMLIB-006 | 2 | Real nm_lib FFI and model load, inference and export |
| REQ-TF-002, REQ-TF-004–007, REQ-TF-009–010 | 7 | Locked TensorFlow runtime, training, import and package tests |
| REQ-TORCH-002, REQ-TORCH-004, REQ-TORCH-006 | 3 | Locked PyTorch runtime and frontend tests |
| REQ-XFW-001 | 1 | Both directions of cross-framework conversion |
| REQ-DYN-001–004 | 4 | Static example, profile, allocation, generated-code and package compatibility checks |
| REQ-DYN-009, REQ-DYN-011 | 2 | Forward Scan runtime, memory and capability conformance |
| REQ-ONNX-001–008 | 8 | Locked ONNX environment and mandatory model conversion tests |
| REQ-CUBECL-001–020 | 20 | Explicit native Metal module (`--cubecl`) |
| REQ-BURN-002–008 | 7 | Burn capture and native comparisons (`--burn`); REQ-BURN-003 stays partial (quantized and custom operations cannot be recorded in Burn 0.22.1) and REQ-BURN-008 until the Linux run |
| [REQ-REL-006](../requirements/release.md#req-rel-006-resolve-the-published-distribution) | 1 | Registry resolution after publication |

The first 67 skipped or partial requirements are expected in the standard configuration and require
fresh passing evidence in the combined native release candidate results.
Only REQ-REL-006 may remain pending within the release scope at candidate acceptance.
It must pass after publication. Explicitly planned requirements remain visible in
the matrix outside the release scope. Any other failed, partial, uncovered or
skipped acceptance requirement blocks the corresponding gate. Follow the [candidate procedure](release-candidate.md). The [local 0.9.0 candidate run on macOS](rc-0.9-macos.md) records the first half.
The ONNX/runtime-shape stage has additional independent
[static compatibility and platform evidence](../../benchmarks/results/dynamic-p0/README.md).
The forward Scan stage has its own [paired platform evidence](../../benchmarks/results/scan-p3/README.md).
The [local ONNX and dynamic computation matrix](onnx-dynamic-local.md)
records the results with the optional backends enabled.
The [CubeCL verification](../../plugins/cubecl/verification/README.md) records the Metal and Linux release runs.
The [corpus evidence](backend-conformance.md) describes the expected acceptance
splits separately from actual test outcomes.

## Reproduce the matrix

From a clean, committed checkout with the pinned toolchains:

```sh
bazel run --lockfile_mode=error //tools/testing:unit_tests
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-cargo
diff -u docs/verification/traceability.md target/mantra/traceability.md
```

Inspect `target/native-tests.json`, `target/mantra/coverage.json` and
`target/mantra/report/index.html`. Review changes to identities, requirement
links, source locations and test results before updating the tracked matrix.
The tracked matrix represents the standard configuration and omits timestamps
and machine-specific paths.

Each test has a role:

- **Acceptance** (`verifies`): contributes to a requirement verdict.
- **Supplementary** (`clarifies`): checks related behavior or context.
- **Technical**: checks test infrastructure and records its reason.

All cases must be classified. A failed or skipped acceptance case prevents
the associated requirement from being verified. The
[native test guide](../native-tests.md) explains inventory and skip handling.

## Platform evidence

Run the pilot from the same commit on each host. Label native or translated
execution via `G0_IR_EXECUTION_ENV`. Save each complete `target/mantra`
directory separately before starting another run.

Use `--check-release` for both compiler and packaged consumer checks.
Use the [optional backend prerequisites](../native-tests.md#optional-environments)
to run `--local-backends` and optionally `--nm-lib-archive`. On a host without
Mantra, `--platform-only` saves native case and platform metadata.

```sh
bazel run --lockfile_mode=error //tools/mantra:report -- target/mac target/linux
bazel run --lockfile_mode=error //tools/mantra:report -- --release target/mac target/linux target/backends
```

Reports identify exact revisions, platforms, runtime configurations and
individual cases. Preserve the sealed `evidence.json` with all output files.
Compare only matching revisions and configurations. See the
[tool guide](../../tools/mantra/README.md) for the output format.

## Mutation checks

```sh
bazel run --lockfile_mode=error //tools/testing:mutations
```

Append requirement IDs after `--` for a focused run. The runner clones HEAD
into an isolated checkout, applies each fault and executes its designated
acceptance test. It restores the source after each probe and writes a
revisioned report and logs under `target/mutations/<run>/`.

A detected mutation produces the expected test failure. A surviving mutation
passes the designated test. Build failures, missing cases and unrelated
failures are invalid. Surviving or invalid probes fail the command. The
[mutation catalog](../../tools/testing/mutations.py) defines all probes.
The catalog contains 72 probes across 34 active requirements.

## Release verification

The [release candidate procedure](release-candidate.md) describes the native
platform gate, archive checksums, independent consumers and verification
after publication. It includes the optional runtime and mutation evidence.

The [active distribution policy](../requirements/release.md#req-rel-005-approved-first-party-crates)
allows explicitly approved first-party crates. The published-registry
check [REQ-REL-006](../requirements/release.md#req-rel-006-resolve-the-published-distribution)
requires the released packages to be available on crates.io.
