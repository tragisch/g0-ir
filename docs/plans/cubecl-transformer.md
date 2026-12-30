# CubeCL transformer operations plan (0.7 C)

Status: C0 to C4 are complete. [Requirements](../requirements/cubecl.md#req-cubecl-010-multiply-rank-4-matrices-with-two-batch-axes) ·
[Design](../architecture/cubecl.md#des-cubecl-006-transformer-operations) · [Roadmap](../roadmap.md)

## Goal

Execute a transformer block with multi-head attention on CubeCL Metal before the
Burn frontend starts. The three missing operations are rank-4 `MatMul`, `Div`
and `LayerNorm`. The [Burn plan](burn.md) then uses CubeCL for real attention
models.

## Current state

| Area | Today | Change |
| --- | --- | --- |
| `MatMul` | Before C1: rank 2 and 3. The kernel had one batch stride per operand, and `prepare_graph` rejected rank 4. | Done: two batch axes with independent broadcasting |
| `Div` | Before C2: not in the profile. | Done: third variant of the `Add`/`Mul` broadcast kernel |
| `LayerNorm` | Before C3: not in the profile. | Done: row kernel in the style of `Softmax` |
| Profile tests | Before C1: 11 operations and 6 of 40 accepted corpus cases. | Done: 13 operations and 7 of 40 cases are pinned |

The corpus case `attention_block` uses only operations in the extended profile
and is `float32`. Stage C0 confirmed that it is the only newly
accepted case: 7 of 40 instead of 6. Since C3 it runs on Metal.

## Scope

Included: `float32`, static shapes up to rank 4, broadcasting under the existing
core rules, `LayerNorm` with one or more trailing normalized axes and optional
scale and bias.

Outside this milestone: `GELU`, Boolean masks and `Where`, integer inputs and
`Gather`, convolution, `BatchNorm2D`, other data types, new fusion patterns and
matrix kernels, CUDA, Vulkan and ROCm.

Consequences for models: feed-forward layers must use ReLU, attention masks are
rejected, and token embeddings must be computed before the graph.

## Stages and gates

| Stage | Work | Gate |
| --- | --- | --- |
| **C0 Baseline** | Save current numerical results, dispatch counts and paired timings for dense, MLP and attention workloads. Determine the corpus split of the extended profile. | Existing CubeCL tests pass. The expected split is reviewed before kernels change. |
| **C1 Rank-4 MatMul** | Two batch strides per operand, lift the rank check, keep row variants and fusion. | REQ-CUBECL-010 |
| **C2 Div** | Extend the binary kernel and schedule. | REQ-CUBECL-011 |
| **C3 LayerNorm** | Kernel, optional operands, schedule. | REQ-CUBECL-012 |
| **C4 Transformer block** | Repin profile and corpus, run a multi-head block, update capability matrix, README and evidence. | REQ-CUBECL-013 and all of REQ-CUBECL-001 to REQ-CUBECL-009 |

C1, C2 and C3 are separate commits with a failing test first. An operation enters
the advertised profile only together with its kernel, so the profile never
promises unsupported work.

## CubeCL version policy

The plugin pins CubeCL exactly (`=0.11.4`) with its own lockfile. Upgrade only for a
concrete reason, such as a needed fix, new hardware or a new macOS version.

- Make each upgrade a separate change, never together with new operations.
- Run all CubeCL profile, session and Metal tests, and compare paired timings
  with the previous version before accepting it.
- Keep CubeCL types inside `plugins/cubecl`. The core and the graph format stay
  independent of its version.
- All kernels of this milestone live in this repository. Contributions to the
  CubeCL project are not planned.

## Risks

- **Slower rank-2 and rank-3 MatMul.** The extra batch arithmetic could cost time
  in existing workloads. Batch counts and strides are compile-time values, so
  unused axes should disappear. Paired measurements against C0 check this. If
  they show a repeatable slowdown, keep the old kernel for rank 2 and 3.
- **LayerNorm rounding.** A sequential GPU sum would round differently from the
  reference, most visibly for long rows and small variance. C3 therefore uses the
  same eight lanes. Tolerances (1e-5 absolute and relative) were set before the
  first comparison. For constant rows with a large mean, one rounding step of the
  mean is divided by the root of epsilon, so the tests use that bound there.
- **Division on Metal.** Compiler math settings can affect infinities, NaN and
  signed zero. Test them directly. If a case differs, document and reject or
  handle it; do not relax the comparison silently. C2 found one difference: Metal
  flushes subnormal values to signed zero, also in `Add` and `Mul`. This is
  documented and pinned by tests.
- **More accepted graphs.** The wider profile also accepts models that were
  rejected before. The corpus split and rejection tests cover this change.
