# Scan on CubeCL plan

Status: S1 to S3 implemented and verified on Apple M3 (2026-12-30); plan
written before the implementation.
[Requirements](../requirements/cubecl.md#req-cubecl-019-execute-forward-scan-programs-in-a-prepared-session) ·
[Scan program](../specifications/scan-program.md) · [Roadmap](../roadmap.md)

## Goal

Run runtime version 2 Scan programs (one forward axis-0 region with one float32
carry) on CubeCL Metal with the same contract as the reference `ScanSession`:
the body is prepared once, each invocation starts from its supplied carry, an
explicit iteration budget is checked before the first step, length zero returns
the initial carry and an empty output.

## Findings

Read from this repository and the CubeCL 0.11.4 sources on 2026-12-30.

| Finding | Consequence |
| --- | --- |
| `ScanModel` validates the program and checks invocation shapes and budget (`check_shapes`); its body is a concrete graph. Body and length are crate-private. | Add read accessors; reuse the core check, no second Scan contract in the plugin. |
| The CLI forwards Scan programs to plugins that advertise runtime version 2 after checking the body against the profile; `plugin::serve` rejects every version but 1. | Add a `Backend::emit_scan` hook with an unsupported default and dispatch version 2 in `serve` only when advertised. Other plugins keep rejecting it. |
| `CubeClSession` holds one concrete graph with its constants and buffers and validates inputs before any write. | Prepare the body once as a concrete session and run it once per step. |
| The P3 Custom-RNN body (`plugins/onnx/scan_example.py`) uses MatMul, Add and Tanh. CubeCL has no Tanh; CubeCL 0.11.4 offers an f32 `tanh` intrinsic. | Add Tanh as an elementwise kernel; it also becomes available to runtime version 1 graphs. Accuracy is measured against the reference before the gate. |
| Session outputs are read back to the host per call. | First version: the carry returns to the host after each step and is uploaded with the next element. Keeping it resident needs buffer aliasing in the session and is left out. |

## Scope

Included: runtime version 2 in the CubeCL profile, plugin and runner
(`--budget`, required for Scan programs), a `CubeClScanSession` API, Tanh.
Excluded: device-resident carry across steps, symbolic body shapes, nested
regions, While and If (REQ-DYN-008, REQ-DYN-017), Core AI Scan.

## Stages and gates

| Stage | Work | Gate |
| --- | --- | --- |
| S1 | Core: `ScanModel` accessors, `Backend::emit_scan`, `serve` dispatch for advertised version 2 | Existing plugins still reject version 2 with the same message; a test backend that advertises it receives the document. |
| S2 | CubeCL: Tanh kernel, `CubeClScanSession`, profile, plugin and runner | Unit and profile tests; runner rejects a Scan program without `--budget`. |
| S3 | Verification on Apple M3 | Lengths 0, 1, 13 and 1000 of a tanh RNN cell and the ONNX Custom-RNN through import, plugin and runner match the reference `ScanSession` within `1e-5 + 1e-5·|ref|` (fixed before the run) for carry and every output; budget exhaustion and wrong shapes fail before any dispatch; one body preparation; GPU memory in use after length 1000 equals that after length 1 within the declared output bytes. |

## Results

- S1: `Backend::emit_scan` (default: unsupported) and `serve` dispatch for
  advertised runtime version 2; existing plugins keep their rejection.
- S2: Tanh met the tolerance (max difference 1.2e-7 on Apple M3) and is in the
  profile; the conformance graph `standalone_activation` is admitted as a
  consequence. The imported Custom-RNN wrote its public Identity output as
  `Where(true, next, next)`, which CubeCL rejected; the plugin now admits
  `Where(c, x, x)` with a constant scalar `bool` as a copy, next to the
  NaN-preserving ReLU form. Other `Where` forms stay rejected.
- S3: the tanh RNN cell (lengths 0, 1, 13, 1000, 1 in one session) and the
  imported Custom-RNN (0, 1, 13, 1000, also against the independent recurrence)
  match the reference within the tolerance (max 1.5e-7). Budget, length and
  shape errors dispatch nothing; the body is prepared once; 2,048 GPU bytes are
  in use for every length. The runner path matches `g0-ir run`.
- Requirement REQ-CUBECL-017 stated that runtime version 2 stays rejected; its
  acceptance now defers version 2 to REQ-CUBECL-019.

## Risks

- Metal `tanh` may be less accurate than the reference. If it misses the
  tolerance, Tanh stays out of the profile and the Scan stages use bodies
  without it; the tolerance is not widened.
- Per-step host round trips make long scans slow; this is recorded, not
  optimized, in this plan.
