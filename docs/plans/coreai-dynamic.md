# Dynamic Core AI sessions plan

Status: E1 to E3 implemented and verified on macOS ARM64 (2026-12-30); plan
written before the implementation.
[Requirements](../requirements/backends.md#req-coreai-010-emit-runtime-graphs-with-dynamic-dimensions) ·
[Design](../architecture/backends.md#des-coreai-005-dynamic-dimensions-in-one-prepared-session) ·
[Roadmap](../roadmap.md)

## Goal

One native Core AI session runs a runtime graph (runtime version 1, from ONNX
or PyTorch) for changing batch and sequence sizes, A → B → A, without
preparing a model per binding. The 0.8 CubeCL work supplies the runtime graph
format, the dynamic transformer fixtures and the reference results.

## Findings (2026-12-30)

- `coreai-core` 1.0.0b2 authors `TensorSpec` dimensions of `-1` as dynamic
  dimensions. A dynamic MLP authored this way runs for batch 1, 2 and 7 in the
  Python runtime.
- Reshape targets that copy runtime extents can be computed in the graph:
  `get_shape`, `slice_` and `concat` with `uint32` pieces, then `reshape`.
  `int32` or `int64` pieces fail with "expected the same element type for
  all inputs to concat". The ONNX transformer fixture of CubeCL D5
  (`plugins/cubecl/tests/fixtures/transformer-onnx.json`, Reshape targets
  `[0, 0, 2, 4]` and `[0, 0, 8]` in copy-zero mode) authored this way matched
  the reference executor at (B, S) = (1, 3), (4, 7), (2, 1), (1, 3) with a
  largest difference of 1.6e-7.
- The Swift runtime exposes `NDArrayDescriptor.hasDynamicShape` and
  `resolvingDynamicDimensions(_:)`. The 0.7 session rejects dynamic ports
  ("expected a concrete noninterleaved tensor").
- The alternative of the 0.7 plan, one prepared model per binding with a
  cache, is not needed while Core AI accepts dynamic dimensions. It stays the
  fallback if a later profile needs concrete shapes.

## Scope

Included: runtime version 1 graphs with `float32` ports, symbolic dimensions in
any input axis, operations whose authoring depends only on rank and constant
extents, Reshape targets with fixed entries and copy-zero entries, one output.
The native session validates rank, dtype and fixed extents, sizes input
storage for each binding and returns the output with its runtime shape.

Excluded: Reshape targets with `-1` whose other entries are not all fixed,
Slice, Pad, Expand and pooling with runtime extents (rejected with the node
and reason), runtime version 2 (Scan), data-dependent extents,
dimension bounds enforcement beyond what the runtime graph declares, and the
Python runner. Runtime graphs that only use fixed dimensions keep the static
path.

## Stages and gates

| Stage | Work | Gate |
| --- | --- | --- |
| **E1 Plugin** | `g0-ir-coreai` advertises runtime version 1, checks the runtime profile and emits `-1` port dimensions and computed Reshape targets. Specialized and runtime emission share one lowering. | REQ-COREAI-010 |
| **E2 Native session** | Dynamic ports in `PreparedSession` and the runner: validation before any write, storage per binding, A → B → A, failure and retry with the same session. | REQ-COREAI-011 |
| **E3 Evidence** | ONNX and PyTorch dynamic transformers through the native runner at four bindings against the reference executor and the CubeCL result; rejections pinned. | REQ-COREAI-011 |

Tolerance, fixed before the first run: `|g0 - reference| <= 1e-5 + 1e-5 *
|reference|`, the tolerance of the CubeCL 0.8 runtime comparisons.

## Results

- E1: `g0-ir-coreai` advertises runtime version 1. The graph is specialized at
  two disjoint sets of probe extents and lowered with the static path; the two
  programs must be identical after port dimensions and copied Reshape entries
  become dynamic. Every other dependence on a runtime extent is rejected with
  its node.
- E2: the native session needs the runtime graph as a signature for dynamic
  ports (`--signature`). Without it Core AI accepted one binding that violates
  the graph's dimensions and aborted the process in MPSGraph on another.
- E3: both transformers and the runtime attention graph match the reference
  executor at all four bindings under `auto` and `gpu`. The CPU-only
  specialization returned wrong extents for a batched MatMul inside the
  transformer; isolated MatMuls with the same dynamic shapes were correct. The
  session refuses `cpu` for dynamic models instead of widening anything.
- The PyTorch template path (`plugins/pytorch/export.py`) yields runtime graphs
  only through the library (`RuntimeGraph::from_template`), not the CLI, so the
  native evidence uses the torch.onnx.export model for PyTorch.

## Risks

- **Beta runtime behavior.** Dynamic dimensions may fail for some operations on
  some compute units. Every accepted operation is covered by a native run; a
  failure narrows the runtime profile instead of the tolerance.
- **Silent wrong extents.** Placeholder extents of runtime graphs must never
  reach emitted constants. The plugin rejects every operation whose lowering
  reads non-constant extents, and a test pins each rejection.
- **Storage growth.** Input storage follows the current binding only, so memory
  is bounded by the largest binding in use.
