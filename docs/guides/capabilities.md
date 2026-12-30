# Backend capabilities

This matrix inventories the advertised capability profiles of the 0.9.0
candidate for static graphs. See the [ONNX conversion profile](../../plugins/onnx/README.md),
[runtime shapes](../specifications/runtime-shapes.md) and [Scan](../specifications/scan-program.md) for additional coverage. Use it to select prospective targets before converting a model.

- **Listed:** the feature appears in the advertised profile.
- **Limited:** the operation appears with additional profile rules or attribute limits.
- **Promoted:** computation uses float32.
- **—:** the feature is absent from the profile.

**Actual graph support depends on the combination of operation, dtype,
operand role, shape, attributes and state.** For example, Core AI lists
`int64` and `Mul`. Its role checks reject integer multiplication. Acceptance
of a concrete graph requires the complete profile and emission checks.
Numerical execution evidence comes from the backend conformance results.
Inspect the live profile for the intended graph:

```sh
g0-ir capabilities rust
g0-ir capabilities pytorch
g0-ir capabilities tensorflow
g0-ir capabilities coreai
g0-ir capabilities nm_lib
g0-ir capabilities cubecl # when the optional plugin is installed
```

Install the included plugins as described in the [installation guide](installation.md).
The [operation specification](../specifications/operations.md) defines semantics;
this table summarizes target support. See [backend conformance evidence](../verification/backend-conformance.md)
for accepted and rejected corpus graphs and runtime coverage.

## Data types and graph features

| Item | Rust | PyTorch | TensorFlow | Core AI | nm_lib |
| --- | --- | --- | --- | --- | --- |
| `float16` | — | Listed | — | Listed | Promoted |
| `bfloat16` | — | Listed | — | Listed | Promoted |
| `float32` | Listed | Listed | Listed | Listed | Listed |
| `float64` | Listed | Listed | — | Listed | — |
| `int8` | — | Listed | — | Listed | — |
| `uint8` | — | Listed | — | Listed | — |
| `int32` | Listed | Listed | Listed | Listed | — |
| `int64` | Listed | Listed | Listed | Listed | Listed |
| `bool` | Listed | Listed | — | Listed | Listed |
| External weights | Listed | Listed | Listed | — | Listed |
| Quantized weights | Listed | — | — | — | — |
| Multiple outputs | Listed | Listed | Listed | — | — |
| Opsets | 1, 2, 3, 4, 5 | 1, 2, 3, 4, 5 | 1, 2, 3, 4, 5 | 1, 2, 3, 4, 5 | 1, 2, 3 |

Core AI advertises opsets 1–5 but lowers only operations introduced in 1–3,
with dtype restrictions by operand role. It can receive external float32
weights inlined by G0-IR using `--weights`. PyTorch rejects delayed feedback and packed int8 corpus cases. TensorFlow and nm_lib have profile and runtime restrictions. See the [plugin documentation](../../plugins/README.md) for target-specific limits.

## Operations

| Item | Rust | PyTorch | TensorFlow | Core AI | nm_lib |
| --- | --- | --- | --- | --- | --- |
| `Input` | Listed | Listed | Listed | Listed | Listed |
| `Constant` | Listed | Listed | Listed | Listed | Listed |
| `Add` | Listed | Listed | Listed | Listed | Limited |
| `Sub` | Listed | Listed | Listed | Listed | Limited |
| `Mul` | Listed | Listed | Listed | Listed | Limited |
| `Div` | Listed | Listed | Limited | Listed | Limited |
| `Neg` | Listed | Listed | Limited | Listed | — |
| `Exp` | Listed | Listed | Limited | Listed | — |
| `Sqrt` | Listed | Listed | Limited | Listed | — |
| `GELU` | Listed | Listed | Limited | Listed | Limited |
| `SiLU` | Listed | Listed | Limited | Listed | — |
| `MatMul` | Listed | Listed | Limited | Listed | Limited |
| `ReduceMean` | Listed | Listed | Limited | Listed | — |
| `ReduceSum` | Listed | Listed | Limited | Listed | — |
| `ReduceMax` | Listed | Listed | — | Listed | Limited |
| `Concat` | Listed | Listed | — | Listed | — |
| `Gather` | Listed | Listed | Listed | Listed | Listed |
| `Slice` | Listed | Listed | — | Listed | Listed |
| `Expand` | Listed | Listed | Listed | Listed | Listed |
| `Squeeze` | Listed | Listed | — | Listed | Listed |
| `Unsqueeze` | Listed | Listed | — | Listed | Listed |
| `Pad` | Listed | Listed | — | Listed | — |
| `Where` | Listed | Listed | — | Listed | Listed |
| `Conv2D` | Listed | Listed | Limited | Listed | Limited |
| `MaxPool2D` | Listed | Listed | Limited | Listed | Limited |
| `AveragePool2D` | Listed | Listed | Limited | Listed | — |
| `BatchNorm2D` | Listed | Listed | Limited | Listed | — |
| `LayerNorm` | Listed | Listed | Limited | Listed | Limited |
| `RMSNorm` | Listed | Listed | Limited | Listed | — |
| `ReLU` | Listed | Listed | Limited | Listed | Limited |
| `Sigmoid` | Listed | Listed | Limited | Listed | Limited |
| `Tanh` | Listed | Listed | Limited | Listed | Limited |
| `Softmax` | Listed | Listed | Limited | Listed | Limited |
| `MaskedSoftmax` | Listed | Listed | Limited | — | — |
| `Reshape` | Listed | Listed | Listed | Listed | Listed |
| `Transpose` | Listed | Listed | Listed | Listed | Listed |
| `Equal` | Listed | Listed | — | Listed | Listed |
| `Less` | Listed | Listed | — | Listed | — |
| `LessOrEqual` | Listed | Listed | — | Listed | — |
| `Greater` | Listed | Listed | — | Listed | — |
| `GreaterOrEqual` | Listed | Listed | — | Listed | — |
| `Not` | Listed | Listed | — | Listed | Listed |
| `And` | Listed | Listed | — | Listed | — |
| `Or` | Listed | Listed | — | Listed | — |
| `Cast` | Listed | Listed | — | Listed | Listed |
| `Range` | Listed | Listed | — | Listed | Listed |
| `Erf` | Listed | Listed | Limited | Listed | — |
| `Log` | Listed | Listed | Limited | Listed | — |
| `Abs` | Listed | Listed | Limited | — | — |
| `Sin` | Listed | Listed | Limited | — | — |
| `Cos` | Listed | Listed | Limited | — | — |
| `Pow` | Listed | Listed | Limited | — | — |
| `Min` | Listed | Listed | Limited | — | — |
| `Max` | Listed | Listed | Limited | — | — |
| `Clip` | Listed | Listed | Limited | — | — |
| `ReduceMin` | Listed | Listed | — | — | — |
| `ArgMax` | Listed | Listed | — | — | — |

## CubeCL Metal (optional 0.7 backend)

| Feature | CubeCL |
| --- | --- |
| Device | Apple Silicon, native Metal |
| Data type and layout | Contiguous FP32, rank 0–4, positive extents |
| MatMul | Rank 2–4, batch broadcasting |
| Elementwise | Add, Mul, Div (broadcast), ReLU, Tanh; subnormal values flush to signed zero |
| ONNX ReLU and Identity | `Where(Less(x, 0), 0, x)` with a scalar zero runs as one NaN-preserving ReLU, `Where(c, x, x)` with a constant scalar `bool` as a copy; `Less`, `Where` and `bool` only in these forms |
| Shape and reduction | Reshape, Transpose, last-axis Softmax, ReduceSum/Mean |
| Normalization | LayerNorm over trailing axes, optional scale and bias |
| Weights and ports | Inline/GIRW FP32, multiple inputs/outputs |
| Runtime shapes | Runtime version 1 in the plugin, the runner and `CubeClRuntimeSession` |
| Scan programs | Runtime version 2 in the plugin, the runner (`--budget`) and `CubeClScanSession`; body prepared once, carry via the host per step |
| Unsupported | State, quantization, explicit layout, other dtypes and operations |

The [CubeCL guide](../../plugins/cubecl/README.md) describes the isolated
build and persistent runner. The native corpus accepts 8 of 40 graphs.
Transformer blocks run with multi-head attention, LayerNorm and ReLU feed-forward
layers. Attention masks, GELU and token embeddings are rejected.
