# Burn frontend plan (0.9)

Status: B0 to B5 implemented in [`plugins/burn`](../../plugins/burn/README.md) and
verified on macOS ARM64; the Linux run of B5 is open. [Requirements](../requirements/burn.md) ·
[Design](../architecture/burn.md) · [Roadmap](../roadmap.md)

## Goal

Train a model in Burn, export it to G0-IR and get equivalent predictions from
every G0-IR backend that accepts the graph. Each weight remains traceable to its
Burn module parameter. Burn is used for static networks only. 0.9 is the next
published release and follows [dynamic execution on CubeCL](cubecl-dynamic.md) (0.8).

## Findings

Read from the Burn 0.22.1 sources and crates.io on 2026-12-28. The B0 capture
results follow in the next section.

| Finding | Consequence |
| --- | --- |
| 0.22.1 is the latest stable release. 0.23 is in pre-release and changes capture-related behavior such as random keys. | Pin `=0.22.1`. Upgrade in a separate change. |
| Burn 0.22.1 declares Rust 1.95 as its minimum. The G0-IR core supports 1.85. | Separate workspace and lockfile. The core minimum stays. |
| Capture records one concrete call. Shapes and attributes are fixed values. | Static graphs only, without a later dynamic extension. |
| Parameters are recorded as constants without names. | Parameter identity is work for this frontend and its main risk. |
| Linear, convolution, normalization, GELU and softmax remain single operations. | Direct lowering is possible for the reference models. |
| Reading boundary identifiers needs Burn's `extension` feature. | Enable `capture`, `extension` and a CPU backend. |
| Burn's `MultiHeadAttention` uses rank-4 `MatMul` and a scalar division. CubeCL lacked both and `LayerNorm` before 0.7 C. | The [CubeCL transformer extension](cubecl-transformer.md) (0.7 C) comes first. |
| Seeding panics and quantized tensors are unsupported during capture. | Reject or document both. |

## B0 results

Executed on 2026-12-29 with a throwaway capture of an MLP (vector of `Linear`,
`Dropout`, `Relu`), a CNN (`Conv2d`, `BatchNorm`, `MaxPool2d`, `Linear`) and an
attention block (`LayerNorm`, `MultiHeadAttention`, one `Linear` used twice),
also on an autodiff device. The gate is met: every model captures and every
used parameter is matched by identifier.

| Observation | Consequence |
| --- | --- |
| The visitor sees each parameter with its `ParamId` and capture `TensorId` after the move; `visit_float_with_path` is not called, so the visitor tracks the path from `enter_module`. | Paths such as `layers.0.weight` and `attention.query.weight`. |
| Batch-norm running statistics are visited like parameters. | `norm.running_mean` and `norm.running_var` are named by path. |
| A layer used twice is visited and recorded once. A layer cloned into two fields has one `ParamId` and two capture tensors. | Join by `ParamId`; list every path. |
| `Dropout` records nothing in inference form. | No dropout handling in the lowering. |
| `Linear` records `Matmul`, `Reshape` of the bias and `Add`; it does not stay one operation. `MultiHeadAttention` records `Reshape`, `SwapDims`, `Matmul`, `DivScalar` and `Softmax`. | Lower the primitive operations; the combined `Linear` and `Attention` operations stay optional. |
| A declared input also appears as `Init` with a value. | `Init` produces no node; values become constants only when an operation uses them. |
| Capture on an autodiff device succeeds. | The frontend rejects modules whose devices are autodiff devices. |
| Running states share their storage between module clones, so moving the clone moves the caller's module. Found in B1. | The library restores the caller's tensors after the capture. |
| Burn's default integer is `int32`; the reference executor computes integers as `int64` and lacks integer reductions. Found in B2. | Widen `int32` to `int64`; reject integer reductions and `ArgMax`. |

## Approaches

| Approach | Advantage | Disadvantage |
| --- | --- | --- |
| **A. Library called from the user's crate (proposed)** | Works with any Burn model, has access to module paths and `ParamId`. | The user writes a few lines of Rust. No generic CLI import. |
| B. Serialized `GraphIr` read by a CLI plugin | Fits the existing CLI frontend protocol. | The user still needs capture code. Requires a second file format tied to one Burn version and loses parameter names unless extended. |
| C. Import only Burn weight files into a given G0-IR graph | Small. | The architecture must be rebuilt by hand. Does not meet the goal. |

## Scope

Included: static inference graphs, `float32` parameters, `int32`/`int64` index
inputs, Boolean masks, MLP, CNN and attention models, inline and `.girw` weights.

Not planned for Burn: runtime shapes. Outside 0.9: training or gradients in
G0-IR, recurrent state, quantized parameters, G0-IR to Burn export, new opset operations and
publication on crates.io.

## Initial operation profile

Stage B0 confirmed this table. The [published matrix](../../plugins/burn/README.md#operation-profile)
supersedes it.

| Burn operation | G0-IR | Restriction |
| --- | --- | --- |
| `Linear` | `MatMul`, optional `Add` | Input rank 2 or higher |
| `Matmul` | `MatMul` | Float |
| `Conv2d` | `Conv2D` | NCHW, OIHW |
| `MaxPool2d`, `AvgPool2d` | `MaxPool2D`, `AveragePool2D` | No ceiling mode, dilation 1 |
| `BatchNorm` | `BatchNorm2D` | Rank 4, supplied statistics |
| `LayerNorm` | `LayerNorm` | Last axis |
| `Relu`, `Sigmoid`, `Tanh`, `Softmax` | Same operation | |
| `Gelu` | `GELU` with `approximate = "none"` | |
| `Embedding`, `Select` | `Gather` | `int32` or `int64` indices |
| `Add`, `Sub`, `Mul`, `Div` and scalar forms | Same operation, scalar as constant | |
| `Reshape`, `SwapDims`, `Permute`, `Expand`, `Slice`, `Cat` | `Reshape`, `Transpose`, `Expand`, `Slice`, `Concat` | |
| `MaskFill`, `MaskWhere` | `Where` | Boolean mask |
| `MeanDim`, `SumDim`, `MaxDim` | `ReduceMean`, `ReduceSum`, `ReduceMax` | Float, kept dimension |
| Comparisons, `Cast` | Same operation | Core dtype rules |

Burn's combined `Attention` operation is rejected at first. Burn's
`MultiHeadAttention` layer calls matrix multiplication and softmax directly
in its regular forward pass.

## Stages and gates

| Stage | Work | Gate |
| --- | --- | --- |
| **B0 Feasibility** | Throwaway capture of MLP, CNN and attention with Burn 0.22.1. List the recorded operations. Check parameter identifiers after device transfer, shared parameters, running statistics, dropout and uninitialized parameters. | Every reference model captures. Each used parameter is matched by identifier. Otherwise stop and revise the design. |
| **B1 Skeleton and boundaries** | Isolated workspace, locked builds, capture API, ports, errors, deterministic naming. | REQ-BURN-001, REQ-BURN-002 |
| **B2 Lowering** | Published operation matrix, conversion and rejection tests against Burn CPU. | REQ-BURN-003 |
| **B3 Identity and weights** | Paths, `ParamId` report, shared and unused parameters, inline and `.girw` output. | REQ-BURN-004, REQ-BURN-005 |
| **B4 Trained models** | Reproducible training fixtures, inference form, CPU comparisons with reference and generated Rust. | REQ-BURN-006, CPU part of REQ-BURN-007 |
| **B5 Native comparison and delivery** | Burn Metal with fusion, CubeCL, native Core AI, example, guide, Linux run, evidence. | REQ-BURN-007, REQ-BURN-008 |

Tolerances, fixed on 2026-12-30 before the first trained comparison: CPU
engines (reference executor, generated Rust) pass when
`|burn - g0| <= 1e-5 + 1e-4 * |burn|` for every element. B5 applies the same
tolerance, read from the fixtures, to Burn Metal with fusion, CubeCL and native
Core AI (CPU-only and GPU-preferred); it was in place before the first native
run and is recorded in the evidence. No native result needed more.

B2 and B3 can proceed independently after B1. Every implementation stage starts
with a failing acceptance test. Remove `Planned` from a requirement only when
its implementation is linked.

## Risks

- **Parameter matching fails for some module types.** Reparameterized weights
  such as LoRA adapters are computed values. They return an error in 0.9.
- **Running statistics are not visible as parameters.** Resolved in B0: the
  visitor exposes them with their path.
- **CubeCL covers only part of the models.** After 0.7 C it accepts unmasked
  attention with ReLU. It still rejects the CNN, attention masks and GELU.
  Pinned rejections are valid results. The attention fixture for CubeCL
  therefore uses ReLU and no mask.
- **Numerical differences on GPU.** Fix tolerances from operation properties and
  existing corpus rules before running comparisons. Do not widen them to pass.
- **Burn API changes.** All Burn types stay behind the plugin boundary.

## Decisions for review

1. Approach A, a library without a generic CLI import.
2. Static shapes only (decided 2026-12-28), also after 0.9. A second batch size needs
   a second capture. Dynamic models use the ONNX or PyTorch frontend.
3. Burn 0.22.1 instead of the 0.23 pre-release.
4. The [CubeCL transformer extension](cubecl-transformer.md) precedes stage B0
   (completed 2026-12-28). Masks, `GELU` and convolution stay outside CubeCL.
5. Module path as the portable name, `ParamId` only in the capture report.
