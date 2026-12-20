# Operations

The Rust API exposes the operation list through `Operation::ALL`. For each
operation, `as_str()` and `from_str()` use the JSON spelling,
`minimum_opset_version()` gives its first opset, and `attributes()` returns
the required and optional attribute names. Operation-specific validation
checks values and shapes. Unknown extension attributes remain legal.

Each operation produces one static-shape tensor value. Each opset section
introduces its operations. Later versions retain their rules unless a section
explicitly extends them. See the [operation inventory](../requirements/operation-inventory.md)
for builders, rejection examples and corpus coverage.

## Opset 1

| Operation | Inputs | Structural Contract |
| --- | ---: | --- |
| `Input` | 0 | Declares a graph input |
| `Constant` | 0 | Declares a constant; inline/external data optional structurally |
| `Add` | 2 | Matching dtypes; trailing-dimension broadcasting |
| `MatMul` | 2 | Rank-2 `[m, k] x [k, n] -> [m, n]` in Opset 1; batched rank-2+ with broadcast leading dimensions in Opset 2 |
| `ReLU`, `Sigmoid`, `Tanh` | 1 | Output shape and dtype match input |
| `Softmax` | 1 | Shape and dtype preserved; optional integer `axis` in range (default last axis) |
| `Reshape` | 1 | Required `shape`; element count and dtype preserved |
| `Transpose` | 1 | Required `perm` containing every axis once; dtype preserved |

## Opset 2

| Operation | Inputs | Structural Contract |
| --- | ---: | --- |
| `Sub`, `Mul`, `Div` | 2 | Matching dtypes; trailing-dimension broadcasting |
| `Neg`, `Exp`, `Sqrt`, `GELU`, `SiLU` | 1 | Shape and dtype preserved (`GELU.approximate`: `"tanh"` default or `"none"`) |
| `ReduceMean`, `ReduceSum`, `ReduceMax` | 1 | Required non-empty unique `axes`; optional `keepdims` (default `true`) |
| `Concat` | 1+ | Matching rank and dtype; required `axis`; non-axis dimensions match; the selected extent is the sum of input extents |
| `Gather` | 2 | Required `axis`; `int32`/`int64` indices; index shape replaces the selected axis |
| `Slice` | 1 | Required `starts` and `ends`. Ranges are clipped to tensor bounds. Axes default to the first k axes for k starts. Steps default to one and accept every nonzero signed 64-bit stride. |
| `Expand` | 1 | Required `shape` broadcast-compatible with input |
| `Squeeze`, `Unsqueeze` | 1 | Required unique `axes` (removes / inserts size-1 dimensions; Unsqueeze axes refer to output positions) |
| `Pad` | 1 | Required `pads` (`[before_0..n, after_0..n]`); nonnegative margins increase each extent; constant mode only (default; `value` default `0`) |
| `Where` | 3 | `bool` condition and broadcast-compatible true/false tensors |
| `Conv2D` | 2–3 | NCHW data, OIHW weights, optional `[out_c]` bias. Positive `groups` must divide both channel counts. Each filter spans `in_c / groups` channels. |
| `MaxPool2D`, `AveragePool2D` | 1 | NCHW data; required 2D `kernel`, optional `strides` and `pads` (`AveragePool2D` optional boolean `count_include_pad`, default `false`) |
| `BatchNorm2D` | 5 | Preserve NCHW shape; `[c]` scale, bias, mean, variance; `epsilon > 0` (default `1e-5`) |
| `LayerNorm` | 1–3 | Required `normalized_shape` matching trailing axes; optional scale, bias over the trailing normalized axes; preserve shape; `epsilon > 0` (default `1e-5`) |
| `RMSNorm` | 1–2 | Required `normalized_shape` matching trailing axes; optional scale over the trailing normalized axes; preserve shape; `epsilon > 0` (default `1e-5`) |

Conv2D and pooling require at least one complete window on each padded
spatial axis. The effective kernel is `dilation × (kernel − 1) + 1`.
The output size per spatial axis is
`floor((input + both pads − effective kernel) / stride) + 1`.
Padding defaults to zero. Conv2D strides, dilations and groups default
to one. Pool strides default to the kernel size.

## Opset 3

| Operation | Inputs | Structural Contract |
| --- | ---: | --- |
| `Equal`, `Less`, `LessOrEqual`, `Greater`, `GreaterOrEqual` | 2 | Matching dtypes, trailing-dimension broadcasting; `bool` output |
| `And`, `Or` | 2 | `bool` inputs, trailing-dimension broadcasting; `bool` output |
| `Not` | 1 | `bool` input and output of identical shape |
| `Cast` | 1 | Required string `to` naming output dtype; shape preserved |
| `Range` | 0 | Required `start`, exclusive `limit`, non-zero `delta`; 1D `float32`/`float64`/`int32`/`int64` (`max(ceil((limit - start) / delta), 0)` elements); integer outputs require integral attributes and exact integer length arithmetic |
| `Erf`, `Log` | 1 | Shape and dtype preserved |

- `Cast` rules: floats truncate toward zero (saturating, `NaN -> 0`), non-zero -> `true`, `bool -> 0/1`, `int32` wraps to 32 bits.

## Opset 4

| Operation | Inputs | Structural Contract |
| --- | ---: | --- |
| `MaskedSoftmax` | 1 | Shape and dtype preserved; optional integer `axis` in range (default last); required finite float `mask_value` |

- `MaskedSoftmax(x, axis, mask_value)` equals `Softmax(x, axis)` except lanes where all elements equal `mask_value` output `0.0`. Produced by `OptimizationOptions::with_fusions` from attention padding mask subgraphs.

## Opset 5

| Operation | Inputs | Structural Contract |
| --- | ---: | --- |
| `Abs`, `Sin`, `Cos` | 1 | Shape and dtype preserved (`Sin`/`Cos` in radians) |
| `Pow`, `Min`, `Max` | 2 | Matching dtypes; trailing-dimension broadcasting |
| `Clip` | 1 | Shape and dtype preserved; optional `min`, `max` (numbers, not NaN, `min <= max`; a missing bound is unbounded) |
| `ReduceMin` | 1 | Like `ReduceMax`: required non-empty unique `axes`; optional `keepdims` (default `true`) |
| `ArgMax` | 1 | Required `axis`, non-empty along `axis`; reduce that axis; optional `keepdims` (default `true`); non-`bool` input; `int64` output |

- `Pow(base, exponent)` follows IEEE 754 `pow` (`powf`): a negative base with a non-integer exponent gives NaN, `1 ^ NaN` is `1`.
- `Min` and `Max` propagate NaN (like `torch.minimum`/`torch.maximum`); `Clip` keeps NaN inputs NaN; `ReduceMin`, like `ReduceMax`, skips NaN.
- `ArgMax` returns the first index of the maximum; NaN counts as larger than every number (as in `torch.argmax`).

## Typing Rules (Core Reference Profiles)

Shared by `ReferenceExecutor` and the built-in `rust` backend. Unless an
operation assigns a distinct role, operands and result share one dtype.
Input and Constant expose their declared types within the execution profile.
Comparisons accept matching float, signed integer or boolean operands and
produce boolean results. Logical operations require booleans. Cast accepts
the profile types and produces its declared target dtype.

- **Arithmetic & NN ops** use `float32` and `float64` (plus emulated `float16`/`bfloat16` in `ReferenceExecutor`), one float type per node. `Add`, `Sub` and `Mul` also run on `int32` and `int64` with two's-complement wrapping at the declared width after each operation. `ArgMax` reads floats and writes `int64`.
- **Data movement** (`Reshape`, `Transpose`, `Concat`, `Gather`, `Slice`, `Expand`, `Squeeze`, `Unsqueeze`, `Pad`, `Where`): `float32`, `float64`, `int32`, `int64`, `bool` (plus `float16`/`bfloat16` in `ReferenceExecutor`).
- **Indexing & conditions**: `Gather` indices are `int32`/`int64` (negative indices wrap from axis length; out-of-bounds is an error); `Where` condition is `bool`.

## Execution & Backend Profiles

### 1. Native `ReferenceExecutor` (Core)

- **Opsets**: 1–5
- **DTypes**: `float32`, `float64` (computed in `f64` by the same generic kernels), emulated `float16`/`bfloat16` (round-to-nearest-even per node), `int32`, `int64`, `bool`
- **Outputs**: Single (`execute`, `execute_typed`) or multiple (`execute_outputs`, `execute_typed_outputs`)
- **Weights**: Inline constants + external `.girw` weights (`float32`, `float64`, `float16`, `bfloat16`) and linearly quantized external weights (`int4`, `uint4`, `int8`, `uint8`, dequantized via `(q - zp) * scale`)

### 2. Built-in `rust` Backend (`g0-ir rust`)

- **Opsets**: 1–5
- **DTypes**: `float32`, `float64`, `int32`, `int64`, `bool`. Both floating types use the [shared accumulation rules](graph.md#matrix-products-and-convolution). Packed matrix panels and the specialized last-axis softmax use `float32`. Results match `ReferenceExecutor` bit for bit.
- **Outputs**: Single or multiple outputs (returns a tuple when `outputs.len() > 1`)
- **Weights**: Inline constants, or external `.girw` weights through `emit_with_resolver` / `--weights <dir>`: `float32` and `float64` weights are inlined (constants with `>= 4096` elements emit compact byte-string literals); linearly quantized `float32` constants (`int4`, `uint4`, `int8`, `uint8` storage, any granularity) are embedded packed and dequantized with `(q - zp) * scale` once, on first use, by the same kernel as `ReferenceExecutor`, so results match it exactly. Runtime memory is that of `float32` weights; the source and binary shrink by 4x (`int8`) to 8x (`int4`).
- **Output**: Dependency-free standalone Rust source (`crates/g0-ir/src/kernels/` embedded automatically when Opset 2–5 kernels are used)

### 3. External Backend Plugins ([`plugins/`](../../plugins/README.md))

External backends declare supported opsets, operations, data types, storage
and restrictions through [capability profiles](plugin-protocol.md#capabilities).
See the [capability matrix](../guides/capabilities.md) for a summary of the
current workspace profiles and [conformance evidence](../verification/backend-conformance.md)
for target acceptance and execution results.
