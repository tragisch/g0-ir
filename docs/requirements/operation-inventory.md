# Operation inventory

The [registry](../../crates/g0-ir/src/graph/operation.rs) and [schema](../../crates/g0-ir/spec/g0-ir-json.schema.json) agree on 57 names. See [the contracts](../specifications/operations.md) for tensor rules, defaults and numerical semantics. Counts refer to distinct input graphs in the [40-case corpus](../../crates/g0-ir/tests/fixtures/conformance/manifest.json), before optimization. Presence alone says nothing about assertion quality, actual execution or backend support.

[Operation contracts](operations.md) check each signature with one native case per operation plus batched MatMul. Each operation has one output. The shared [backend corpus](conformance.md) exercises all 57 operations across 40 graphs and all five opsets. [Backend results](../verification/backend-conformance.md#corpus-results) distinguish acceptance from execution.

Use `Graph::operation` for generic construction. Typed constant builders add `constant_f32`, `constant_f64`, `constant_i64`, `constant_bool` and `constant_external`. Also cover `softmax_with_axis` and `gelu_with_approximation`.

Each section gives the first legal opset. [Batched MatMul](operations.md#req-ops-058-batched-matrix-multiplication)
has its own acceptance case in opset 2. The [operation specification](../specifications/operations.md)
defines signatures, shape and dtype rules, attributes and defaults.
Each row links to an acceptance case and gives a rejection example in
addition to the common arity, attribute and version checks.

## Opset 1 additions

| Operation | Builder | Example rejection | Graphs |
| --- | --- | --- | ---: |
| [`Input`](operations.md#req-ops-001-input) | `input` | Unknown input or producer | 40 |
| [`Constant`](operations.md#req-ops-002-constant) | `constant` | Payload type or length | 30 |
| [`Add`](operations.md#req-ops-003-add) | `add` | Mixed types or incompatible axes | 19 |
| [`MatMul`](operations.md#req-ops-004-matmul) | `matmul` | Inner K mismatch or batch before v2 | 13 |
| [`ReLU`](operations.md#req-ops-005-relu) | `relu` | Changed shape or type | 6 |
| [`Sigmoid`](operations.md#req-ops-006-sigmoid) | `sigmoid` | Changed shape or type | 2 |
| [`Tanh`](operations.md#req-ops-007-tanh) | `tanh` | Changed shape or type | 3 |
| [`Softmax`](operations.md#req-ops-008-softmax) | `softmax` | Axis outside rank | 5 |
| [`Reshape`](operations.md#req-ops-009-reshape) | `reshape` | Changed count or negative size | 7 |
| [`Transpose`](operations.md#req-ops-010-transpose) | `transpose` | Repeated or missing axis | 3 |

## Opset 2 additions

| Operation | Builder | Example rejection | Graphs |
| --- | --- | --- | ---: |
| [`Sub`](operations.md#req-ops-011-sub) | `sub` | Mixed types or incompatible axes | 2 |
| [`Mul`](operations.md#req-ops-012-mul) | `mul` | Mixed types or incompatible axes | 5 |
| [`Div`](operations.md#req-ops-013-div) | `div` | Mixed types or incompatible axes | 1 |
| [`Neg`](operations.md#req-ops-014-neg) | `neg` | Changed shape or type | 1 |
| [`Exp`](operations.md#req-ops-015-exp) | `exp` | Changed shape or type | 1 |
| [`Sqrt`](operations.md#req-ops-016-sqrt) | `sqrt` | Changed shape or type | 1 |
| [`GELU`](operations.md#req-ops-017-gelu) | `gelu` | Unknown approximation | 2 |
| [`SiLU`](operations.md#req-ops-018-silu) | `silu` | Changed shape or type | 1 |
| [`ReduceMean`](operations.md#req-ops-019-reducemean) | `reduce_mean` | Empty, duplicate or invalid axes | 1 |
| [`ReduceSum`](operations.md#req-ops-020-reducesum) | `reduce_sum` | Empty, duplicate or invalid axes | 1 |
| [`ReduceMax`](operations.md#req-ops-021-reducemax) | `reduce_max` | Empty, duplicate or invalid axes | 1 |
| [`Concat`](operations.md#req-ops-022-concat) | `concat` | Other sizes or ranks differ | 3 |
| [`Gather`](operations.md#req-ops-023-gather) | `gather` | Noninteger or out-of-range index | 3 |
| [`Slice`](operations.md#req-ops-024-slice) | `slice` | Zero step or repeated axis | 1 |
| [`Expand`](operations.md#req-ops-025-expand) | `expand` | Incompatible target | 2 |
| [`Squeeze`](operations.md#req-ops-026-squeeze) | `squeeze` | Non-singleton or duplicate axis | 1 |
| [`Unsqueeze`](operations.md#req-ops-027-unsqueeze) | `unsqueeze` | Repeated or invalid output axis | 2 |
| [`Pad`](operations.md#req-ops-028-pad) | `pad` | Negative pad or wrong count | 1 |
| [`Where`](operations.md#req-ops-029-where) | `where_select` | Non-boolean mask or mixed branches | 4 |
| [`Conv2D`](operations.md#req-ops-030-conv2d) | `conv2d` | Invalid groups or window | 6 |
| [`MaxPool2D`](operations.md#req-ops-031-maxpool2d) | `max_pool2d` | Invalid stride or window | 2 |
| [`AveragePool2D`](operations.md#req-ops-032-averagepool2d) | `average_pool2d` | Invalid stride or window | 1 |
| [`BatchNorm2D`](operations.md#req-ops-033-batchnorm2d) | `batch_norm2d` | Wrong channels or nonpositive ε | 1 |
| [`LayerNorm`](operations.md#req-ops-034-layernorm) | `layer_norm` | Wrong suffix or nonpositive ε | 3 |
| [`RMSNorm`](operations.md#req-ops-035-rmsnorm) | `rms_norm` | Wrong suffix or nonpositive ε | 1 |

## Opset 3 additions

| Operation | Builder | Example rejection | Graphs |
| --- | --- | --- | ---: |
| [`Equal`](operations.md#req-ops-036-equal) | `compare` | Mixed inputs or non-boolean output | 3 |
| [`Less`](operations.md#req-ops-037-less) | `compare` | Mixed inputs or non-boolean output | 1 |
| [`LessOrEqual`](operations.md#req-ops-038-lessorequal) | `compare` | Mixed inputs or non-boolean output | 1 |
| [`Greater`](operations.md#req-ops-039-greater) | `compare` | Mixed inputs or non-boolean output | 1 |
| [`GreaterOrEqual`](operations.md#req-ops-040-greaterorequal) | `compare` | Mixed inputs or non-boolean output | 1 |
| [`Not`](operations.md#req-ops-041-not) | `logical_not` | Non-boolean input | 2 |
| [`And`](operations.md#req-ops-042-and) | `logical_and` | Non-boolean or incompatible inputs | 1 |
| [`Or`](operations.md#req-ops-043-or) | `logical_or` | Non-boolean or incompatible inputs | 1 |
| [`Cast`](operations.md#req-ops-044-cast) | `cast` | Unknown or mismatched target | 5 |
| [`Range`](operations.md#req-ops-045-range) | `range`, `range_i64` | Zero delta or wrong length | 1 |
| [`Erf`](operations.md#req-ops-046-erf) | `erf` | Changed shape or type | 1 |
| [`Log`](operations.md#req-ops-047-log) | `log` | Changed shape or type | 1 |

## Opset 4 additions

| Operation | Builder | Example rejection | Graphs |
| --- | --- | --- | ---: |
| [`MaskedSoftmax`](operations.md#req-ops-048-maskedsoftmax) | `masked_softmax` | Nonfinite mask or invalid axis | 1 |

## Opset 5 additions

| Operation | Builder | Example rejection | Graphs |
| --- | --- | --- | ---: |
| [`Abs`](operations.md#req-ops-049-abs) | `abs` | Changed shape or type | 1 |
| [`Sin`](operations.md#req-ops-050-sin) | `sin` | Changed shape or type | 1 |
| [`Cos`](operations.md#req-ops-051-cos) | `cos` | Changed shape or type | 1 |
| [`Pow`](operations.md#req-ops-052-pow) | `pow` | Mixed types or incompatible axes | 1 |
| [`Min`](operations.md#req-ops-053-min) | `min` | Mixed types or incompatible axes | 1 |
| [`Max`](operations.md#req-ops-054-max) | `max` | Mixed types or incompatible axes | 1 |
| [`Clip`](operations.md#req-ops-055-clip) | `clip` | NaN or reversed bounds | 1 |
| [`ReduceMin`](operations.md#req-ops-056-reducemin) | `reduce_min` | Empty, duplicate or invalid axes | 1 |
| [`ArgMax`](operations.md#req-ops-057-argmax) | `argmax` | Invalid or empty axis | 1 |
