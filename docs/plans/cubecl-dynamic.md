# Dynamic execution on CubeCL plan (0.8)

Status: D0 and D1 are complete. D2 is implemented locally and meets its limits (see D2 results). D3 is implemented locally. D4 is implemented locally (see D4 results). D5 is implemented locally (see D5 results). [Requirements](../requirements/cubecl.md#req-cubecl-014-reuse-one-session-across-changing-tensor-shapes) ·
[Design](../architecture/cubecl.md#des-cubecl-007-runtime-session-with-shared-constants) · [Roadmap](../roadmap.md)

## Goal

Load a model with symbolic dimensions once and run it on CubeCL Metal with
changing batch and sequence sizes. Weights stay on the GPU, memory stays bounded
and results match the reference executor. G0-IR keeps defining what a dynamic
graph means; CubeCL executes it.

0.8 is an internal milestone. The next published release is 0.9.

## Findings

Read from this repository and the CubeCL 0.11.4 sources on 2026-12-28, before the
D0 measurements below.

| Finding | Consequence |
| --- | --- |
| `RuntimeGraph::specialize` already binds and checks shapes. `RuntimeSession` keeps up to eight plans for the reference executor. | Reuse the contract. No second shape system in the plugin. |
| `CubeClSession` owns its client, constants and buffers for one concrete graph. | A session per shape uploads all weights again. Constants must be shared between plans. |
| Most kernel sizes are `#[comptime]` arguments. A new size creates a new kernel variant. | Every new shape compiles kernels. |
| CubeCL's Metal backend keeps compiled pipelines in a plain `HashMap` without eviction. It belongs to the device, not to our session. | Evicting a plan or dropping a session does not release its pipelines. Compile-time sizes cannot bound the number of pipelines under many different shapes. |
| `LayerNorm` already receives epsilon as a runtime argument. | Runtime scalars work. D0 confirmed extents and stride arrays as well. |
| `plugin::serve` reads static graph JSON only. | Advertising `runtime_versions: [1]` needs an envelope path in the Rust plugin protocol. |
| ONNX import writes runtime version 1 envelopes. PyTorch export writes load-time templates, a different format that `RuntimeSession` cannot load. | PyTorch needs a conversion before its models can run dynamically. |

## D0 results

Measured on 2026-12-28 on an Apple M3 with a throwaway probe. Both kernel forms ran
alternately in one process and gave bit-equal results.

| Question | Result |
| --- | --- |
| Compilation per new shape | 9 to 19 ms per kernel, 64 ms for the ONNX attention model. A returning shape needs 0.3 to 0.4 ms. |
| Runtime sizes, new shape | 0.2 to 0.3 ms, no compilation |
| Memory growth with compile-time sizes | About 0.1 MiB per shape for the attention model, kept after the session ends. Real but small; compile time is the larger cost. |
| Warm Softmax and small broadcasts | 1.01 to 1.08 times the compile-time kernels |
| Warm broadcast with 8 million values | 1.33 |
| Warm MatMul, one row per thread | 0.76 to 1.21 |
| Warm MatMul, four rows, direct port | 1.9 to 3.7 |
| … row limits resolved before the inner loop | 1.3 to 1.8 |
| … and K and N compiled in | 1.1 to 1.3 |

LayerNorm, reductions and `Transpose` were not measured separately. D2 measures them.

## D2 results

Measured on 2026-12-28 on an Apple M3 at load averages of 8 to 150. Both kernel forms
ran call by call in one process on the same graph and inputs, four rounds of 200
warm calls; the table gives the highest p10 ratio of a round.

| Kernel | Limit | Highest round ratio |
| --- | --- | --- |
| MatMul, K and N from the model | 1.4 | 1.07 to 1.41; 8x384x384x384 and fused 1x1024x768x768 reach 1.41 in single rounds, 1.29 to 1.31 over all rounds |
| MatMul, variable K and N | 1.9 | 1.01 to 1.90 |
| Broadcast and elementwise | 1.4 | 0.98 to 1.03 |
| `Transpose` | 1.4 | 1.03 to 1.13 |
| Softmax | 1.4 | 1.06 to 1.27 |
| Reductions | 1.4 | 1.01 to 1.27 |
| LayerNorm with constant scale or bias | 1.4 | 1.01 to 1.03 (compile-time kernel) |
| LayerNorm without constant operands | 1.4 | 1.10 to 1.16 for widths 64 and 512, 1.45 for width 768; after the vector step below 1.04 to 1.05 and 0.96 |

LayerNorm with a runtime width of 768 first missed the limit in every run (1.43
to 1.47). A follow-up step on 2026-12-29 reads and writes rows whose width is a
multiple of four as vectors of four values, with the lane order of the
compile-time kernel. Measured at load averages of 38 to 53, three forms call by
call in one process, four rounds of 200 warm calls, highest round p10 ratio to
the compile-time kernel:

| Width (rows) | Scalar runtime kernel | Vector runtime kernel |
| --- | --- | --- |
| 64 (512) | 1.15 | 1.04 |
| 512 (4096) | 1.39 | 1.05 |
| 768 (1024) | 1.45 | 0.96 |
| 770 (1024), unaligned | 1.19 | 1.26 (same scalar kernel) |

Unaligned widths keep the scalar kernel; both runs of width 770 time the same
kernel, so their spread is load noise. The vector choice adds one bounded
kernel variant. Results stay bit-equal to the compile-time kernel.

Changes from the D0 design, for review:

- Index kernels collapse axes on the host, divide by multiplication with
  precomputed constants and compute four broadcast outputs per invocation. The
  collapsed rank and dense operands are compile-time choices with at most five and
  four values. Without this, broadcasts reached 2.9.
- LayerNorm keeps its width compile-time when a constant scale or bias fixes it,
  as MatMul does with K and N.

The transformer model with symbolic B and S compiled 10 kernels in its first ten
shapes and none in 130 further ones. One concrete session of a new shape compiles 15.
Concrete sessions are byte-identical to C0, and their buffers, dispatches and
transfers equal D1 in 21 of 21 configurations.

## Approaches

| Approach | Advantage | Disadvantage |
| --- | --- | --- |
| A. Specialize kernels for every shape | Smallest change, existing kernels and speed. | Compilation for each new shape. Pipelines grow without a bound. |
| **B. Runtime-size kernels for dynamic sessions, compile-time kernels for concrete sessions (proposed)** | Number of kernel variants depends on the model, not on the shapes seen. Static path stays untouched. | Two forms of each shape-dependent kernel. Warm calls may be slower. |
| C. Allocate the largest shape and pad | One plan and one set of buffers. | Needs masks, wastes work and changes the model's semantics. |

D0 confirmed approach B with one change for `MatMul`: resolve row limits before the
inner loop, and compile K and N in when the model fixes them. Weight matrices do,
so the number of variants still depends only on the model.

## D3 results

Implemented on 2026-12-29. The CubeCL profile advertises runtime version 1.

- Core: `Backend::emit_runtime` with a default that rejects runtime models,
  `Capabilities::check_runtime` for the shape-independent profile check, shared by
  the CLI and `plugin::serve`, and `RuntimeGraph::graph` for the loaded topology.
  `plugin::serve` passes an envelope to `emit_runtime` only if the profile
  advertises runtime version 1 and rejects runtime version 2.
- Plugin: checks operations, dtypes, state, outputs, ranks, layouts and external
  weights when the model is loaded and writes the envelope unchanged.
  `CubeClRuntimeSession::new` runs the same check.
- Runner: a runtime model runs all invocations of one input file in one runtime
  session.
- Concrete graphs take the unchanged path through the plugin, runner and session.

## D4 results

Implemented on 2026-12-29 in the core, without changes to the PyTorch exporter.

- `serialization::json::template_to_runtime` wraps the template's graph unchanged
  in a runtime version 1 envelope. Declared names become symbols without bounds;
  the runtime reader checks the result, so a name that does not occur directly in
  an input dimension is reported by name. `RuntimeGraph::from_template` loads a
  template in one step.
- A PyTorch export with symbolic `B` and `S` (attention with a two-head reshape,
  LayerNorm and a `B*S` output) runs with five shapes in one `RuntimeSession`.
  Specialized graphs and results equal the template bound with `--dim`.
- Templates, `--dim` and `from_json_with_dimensions` are unchanged. Fault
  injection: `evidence/dynamic/d4-templates/`, 8 of 8 faults caught.
- The CLI has no conversion command; the core API covers the gate.

## D5 results

Implemented on 2026-12-29. The block of REQ-CUBECL-013 (width 8, two heads,
feed-forward width 16) with symbolic B and S comes from ONNX and from a PyTorch
template with the same weights (`plugins/cubecl/tests/fixtures/`). Each runs in
one `CubeClRuntimeSession` over twelve calls with eight distinct shapes in mixed
order and matches `RuntimeSession` of the reference executor (largest difference
1.5e-7). Only the input travels to the device and only the output returns.

Both paths needed changes that the owner approved on 2026-12-29:

- PyTorch exporter: an `expand` to the input's own shape, written by
  `torch.export` for a batched `matmul`, is left out.
- ONNX importer: LayerNormalization and Div map to LayerNorm and Div. Shape
  computations that no node reads after Reshape took their target are left out;
  before, unused int64 constants stayed in the graph.
- CubeCL: `Where(Less(x, 0), 0, x)`, the importer's NaN-preserving ONNX `Relu`,
  runs as one ReLU kernel that keeps NaN. `Less`, `Where` and `bool` enter the
  profile only in this form.
- Runtime session: constants that the optimizer derives from model constants,
  such as the folded weight transposes of a PyTorch `Linear`, are shared by
  content and released when no retained plan uses them. Before, the PyTorch block
  uploaded its weights again with every new shape.

Measured on an Apple M3 at load averages around 8, four rounds
(`evidence/cubecl/d5-transformer/`):

| Model | Dispatches | First call, new shape | Returning shape | Repeated shape | Warm |
| --- | --- | --- | --- | --- | --- |
| ONNX | 25 (one token) or 29 | 0.66 ms median, 308 ms for the first shape of the process | 0.47 ms | 0.46 ms | 0.47 ms |
| PyTorch | 35 or 39 | 0.98 ms median | 0.52 ms | 0.53 ms | 0.50 ms |

Loading a model takes 0.03 ms. After twelve calls both sessions hold eight plans
with 60 buffers (33 kB) and 15 shared constants (2.3 kB), uploaded with the first
shape. PyTorch needs ten more dispatches, for the reshapes around its batched
matrix products. Fault injection: 21 of 21 faults caught after three tests were
added (18 in the first run).

`torch.onnx.export` writes Reshape targets with Shape, Gather and Unsqueeze and
ONNX IR 8. The D5 ONNX fixture is therefore an ONNX graph with Reshape zeros that
copy B and S. A follow-up step on 2026-12-30, approved by the owner, added
Unsqueeze of scalar shape values, Identity of non-output values as aliases and
ONNX IR 8 to 10 to the importer, and Div and LayerNorm to the exporter. The
module's own `torch.onnx.export` is now a third fixture
(`transformer-torch-onnx.json`) with the same dispatches and shared constants as
the hand-built one, which stays for the Reshape-zero path. Fault injection:
`evidence/onnx/torch-export/`.

Remeasurement on a quiet machine (load 4 to 8, `evidence/cubecl/d5-remeasure/`):
MatMul with K and N from the model reaches at most 1.385 per round (limit 1.4;
8x384x384x384 1.30 to 1.32, fused 1x1024x768x768 1.36 to 1.39). The static A/A
control stays within 0.97 to 1.05; C0 against the D3 binaries is 0.88 to 1.07, and
`r2-odd-fused/auto` is 0.98, so the earlier 1.43 was noise.

## Scope

Included: runtime version 1 envelopes, fixed rank up to 4, symbolic and unknown
extents, `float32`, the operations of the current CubeCL profile, inline and
`.girw` weights, Rust session, runner and plugin profile, and conversion of
PyTorch templates.

Outside 0.8:

- Scan, If and Loop on CubeCL. They follow in the control-flow milestone, with the
  host controlling the regions and CubeCL running the bodies.
- Zero extents. The CubeCL profile rejects them; the reference executor accepts them.
- Data-dependent shapes and unknown rank.
- Masks, `GELU`, integer inputs, KV cache management and request batching.
- Dynamic Core AI sessions. They follow separately and can use the results.
- Burn. It stays a [static frontend](burn.md).

## Stages and gates

| Stage | Work | Gate |
| --- | --- | --- |
| **D0 Measurements (done)** | Throwaway probe: preparation, compile and first-call time per new shape, pipeline growth over many shapes, warm cost of runtime sizes for `MatMul`, `Softmax` and a broadcast kernel. Save the static baseline. | Runtime extents and strides work on Metal. Numbers and limits for D1 and D2 are reviewed. Otherwise revise the design. |
| **D1 Session (done)** | `CubeClRuntimeSession` with shared constants and a bounded plan cache, still using the existing kernels. | REQ-CUBECL-014, REQ-CUBECL-015 |
| **D2 Runtime-size kernels (implemented)** | Convert every shape-dependent kernel for dynamic sessions. | REQ-CUBECL-016 |
| **D3 Runner and plugin (implemented)** | Envelopes in runner and plugin protocol, profile advertises `runtime_versions: [1]`. | REQ-CUBECL-017 |
| **D4 PyTorch templates (implemented)** | Convert templates into runtime envelopes in the core. | REQ-DYN-019 |
| **D5 Dynamic transformer (implemented)** | Transformer block with variable batch and sequence size from ONNX and PyTorch, evidence, documentation. | REQ-CUBECL-018 and all of REQ-CUBECL-001 to REQ-CUBECL-013 |

D4 is independent of D1 to D3. Every implementation stage starts with a failing
acceptance test and is a separate commit. The profile advertises runtime graphs
only after D2, because D1 alone does not bound compiled pipelines.

REQ-CUBECL-002 and REQ-CUBECL-008 currently require the rejection of runtime
envelopes. D3 changes both: version 1 is accepted, version 2 stays rejected.

## Measurement rules

- Compare old and new binaries interleaved, on the same inputs, as in 0.7 C.
- Concrete sessions keep byte-identical outputs, dispatch counts, buffers and
  transfers compared with the saved baseline.
- Report a new shape, a returning shape and a repeated shape separately.
- Accepted p10 ratio of warm runtime-size kernels to compile-time kernels, fixed after
  D0: 1.4 for `MatMul` with K and N from the model, 1.9 for `MatMul` with variable K or N,
  1.4 for all other kernels.

## Risks

- **Runtime sizes slow down MatMul.** The compiler loses constant loop bounds.
  D0 confirmed this. The D2 form above limits the loss; the ratios are checked again.
- **Constants depend on the shape after optimization.** The optimizer can fold
  constants per specialized graph. Share only constants that come unchanged from
  the model; folded ones belong to their plan.
- **Shape-dependent plans.** Fusion can differ between shapes. Compare each plan
  with the reference result.
- **Host copies of inline weights.** Each retained plan keeps its concrete graph,
  including inline weight data, in host memory. The GPU holds one copy. Use `.girw`
  packages for large models; removing the host copies needs a change in the core.
- **Memory of eight plans.** Large shapes multiply buffer memory. A byte limit
  complements the plan limit.
- **Device errors.** All plans share one client. An error invalidates the whole
  runtime session, as it does today for a concrete session.
- **CubeCL upgrade.** Cache behavior is an internal detail of version 0.11.4.
  Check it again with every upgrade under the
  [version policy](cubecl-transformer.md#cubecl-version-policy).

## Decisions for review

1. Approach B, with unchanged compile-time kernels for concrete sessions.
2. At most eight cached plans, as in the reference session, plus an optional byte limit.
3. Conversion of PyTorch templates belongs to 0.8.
4. Control flow and dynamic Core AI sessions stay outside 0.8.
