+++
product_id: "G0-IR",
+++

# Operation contracts

Each single-operation case checks the builder, single output, declared attribute lists, extension
acceptance, minimum version through opset 5 and rejection below it. Negative
checks remove required fields, corrupt attribute types and change arity.
For computed outputs the case also changes shape and dtype independently.

Unless specified, x is the float32 row [1,2], y is [2], neg is [-1,2],
the convolution kernel is [1,1,1,1] with weight 2, xv is the vector [1,2],
the image has shape [1,1,1,2] with values [1,2], and the two masks are
[true,false] and [false,true]. Expected vectors use flat order. Float32
absolute error must be below 0.00001. Boolean results use 0 and 1.
The [operation specification](../specifications/operations.md) defines signatures,
attributes and defaults. The [operation inventory](operation-inventory.md)
connects builders and corpus coverage to the acceptance cases below.

# `REQ-OPS-001`: Source operation contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-001"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-002"]

## REQ-OPS-001: Input

Preserve the supplied input.

**Acceptance.** For `input("o", f(&[1,2]))` require float32 shape [1,2] and values [1,2].

## REQ-OPS-002: Constant

Expose the inline payload without runtime binding.

**Acceptance.** For `constant_f32("o", f(&[1,2]), [1.,2.])` require float32 shape [1,2] and values [1,2].

# `REQ-OPS-003`: Elementwise arithmetic and activation contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 1 and docs/specifications/operations.md / Opset 2 and docs/specifications/operations.md / Opset 3 and docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-005", "REQ-OPS-006", "REQ-OPS-007", "REQ-OPS-011", "REQ-OPS-012", "REQ-OPS-013", "REQ-OPS-014", "REQ-OPS-015", "REQ-OPS-016", "REQ-OPS-017", "REQ-OPS-018", "REQ-OPS-046", "REQ-OPS-047", "REQ-OPS-049", "REQ-OPS-050", "REQ-OPS-051", "REQ-OPS-052", "REQ-OPS-053", "REQ-OPS-054", "REQ-OPS-055"]

## REQ-OPS-003: Add

Broadcast the trailing singleton before addition.

**Acceptance.** For `add("o", x, y)` require float32 shape [1,2] and values [3,4].

## REQ-OPS-005: ReLU

Clamp negative entries to zero.

**Acceptance.** For `relu("o", neg)` require float32 shape [1,2] and values [0,2].

## REQ-OPS-006: Sigmoid

Apply the logistic function.

**Acceptance.** For `sigmoid("o", x)` require float32 shape [1,2] and values [0.7310586,0.8807971].

## REQ-OPS-007: Tanh

Apply the hyperbolic tangent.

**Acceptance.** For `tanh("o", x)` require float32 shape [1,2] and values [0.7615942,0.9640276].

## REQ-OPS-011: Sub

Subtract a broadcast operand in input order.

**Acceptance.** For `sub("o", x, y)` require float32 shape [1,2] and values [-1,0].

## REQ-OPS-012: Mul

Multiply by a broadcast operand.

**Acceptance.** For `mul("o", x, y)` require float32 shape [1,2] and values [2,4].

## REQ-OPS-013: Div

Divide in input order with a broadcast denominator.

**Acceptance.** For `div("o", x, y)` require float32 shape [1,2] and values [0.5,1].

## REQ-OPS-014: Neg

Reverse signs.

**Acceptance.** For `neg("o", x)` require float32 shape [1,2] and values [-1,-2].

## REQ-OPS-015: Exp

Compute the natural exponential.

**Acceptance.** For `exp("o", x)` require float32 shape [1,2] and values [2.7182817,7.389056].

## REQ-OPS-016: Sqrt

Compute the nonnegative square root.

**Acceptance.** For `sqrt("o", x)` require float32 shape [1,2] and values [1,1.4142136].

## REQ-OPS-017: GELU

Use the tanh approximation by default.

**Acceptance.** For `gelu("o", x)` require float32 shape [1,2] and values [0.841192,1.9545977].

## REQ-OPS-018: SiLU

Multiply by the logistic function.

**Acceptance.** For `silu("o", x)` require float32 shape [1,2] and values [0.7310586,1.7615942].

## REQ-OPS-046: Erf

Apply the error function.

**Acceptance.** For `erf("o", x)` require float32 shape [1,2] and values [0.8427008,0.9953223].

## REQ-OPS-047: Log

Compute the natural logarithm.

**Acceptance.** For `log("o", x)` require float32 shape [1,2] and values [0,0.6931472].

## REQ-OPS-049: Abs

Take absolute values.

**Acceptance.** For `abs("o", neg)` require float32 shape [1,2] and values [1,2].

## REQ-OPS-050: Sin

Take the sine in radians.

**Acceptance.** For `sin("o", x)` require float32 shape [1,2] and values [0.841471,0.9092974].

## REQ-OPS-051: Cos

Take the cosine in radians.

**Acceptance.** For `cos("o", x)` require float32 shape [1,2] and values [0.5403023,-0.4161468].

## REQ-OPS-052: Pow

Raise each element to a broadcast exponent.

**Acceptance.** For `pow("o", x, y)` require float32 shape [1,2] and values [1,4].

## REQ-OPS-053: Min

Choose the smaller broadcast element.

**Acceptance.** For `min("o", x, y)` require float32 shape [1,2] and values [1,2].

## REQ-OPS-054: Max

Choose the larger broadcast element.

**Acceptance.** For `max("o", x, y)` require float32 shape [1,2] and values [2,2].

## REQ-OPS-055: Clip

Use unbounded limits when both bounds are absent.

**Acceptance.** For `clip("o", x, None, None)` require float32 shape [1,2] and values [1,2].

# `REQ-OPS-004`: Matrix product contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-003"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-058"]

## REQ-OPS-004: MatMul

Contract the shared dimension against the column [3,4].

**Acceptance.** For `matmul("o", x, column)` require float32 shape [1,1] and values [11].

## REQ-OPS-058: Batched matrix multiplication

Batched MatMul requires opset 2 even though matrices are supported since opset 1.

**Acceptance.** Multiply [2,1,2] by [2,1] and check [2,1,1] with values [3,7]. Reject the same operands under opset 1.

# `REQ-OPS-008`: Softmax and masked normalization contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-004"
- **Source:** "docs/specifications/operations.md / Opset 1 and docs/specifications/operations.md / Opset 4"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-048"]

## REQ-OPS-008: Softmax

Normalize along the last axis by default.

**Acceptance.** For `softmax("o", x)` require float32 shape [1,2] and values [0.2689414,0.7310586].

## REQ-OPS-048: MaskedSoftmax

Zero a fully masked lane.

**Acceptance.** For `masked_softmax("o", y, -1, 2.)` require float32 shape [1] and values [0].

# `REQ-OPS-009`: Shape, indexing and selection contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 1 and docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-010", "REQ-OPS-022", "REQ-OPS-023", "REQ-OPS-024", "REQ-OPS-025", "REQ-OPS-026", "REQ-OPS-027", "REQ-OPS-028", "REQ-OPS-029"]

## REQ-OPS-009: Reshape

Preserve the flat order and element count.

**Acceptance.** For `reshape("o", x, [2])` require float32 shape [2] and values [1,2].

## REQ-OPS-010: Transpose

Exchange the two axes.

**Acceptance.** For `transpose("o", x, [1,0])` require float32 shape [2,1] and values [1,2].

## REQ-OPS-022: Concat

Join two rows along their final dimension.

**Acceptance.** For `concat("o", vec![x,neg], 1)` require float32 shape [1,4] and values [1,2,-1,2]. Reject overflowing dimensions in builders and manually edited graphs.

## REQ-OPS-023: Gather

Select columns with integer indices [1,0].

**Acceptance.** For `gather("o", x, indices, 1)` require float32 shape [1,2] and values [2,1].

## REQ-OPS-024: Slice

Use sequential axes and unit steps by default.

**Acceptance.** For `slice("o", x, [0,1], [1,2], None, None)` require float32 shape [1,1] and values [2].

## REQ-OPS-025: Expand

Replicate a singleton dimension.

**Acceptance.** For `expand("o", x, [2,2])` require float32 shape [2,2] and values [1,2,1,2].

## REQ-OPS-026: Squeeze

Remove the leading singleton.

**Acceptance.** For `squeeze("o", x, [0])` require float32 shape [2] and values [1,2].

## REQ-OPS-027: Unsqueeze

Insert a singleton at position one.

**Acceptance.** For `unsqueeze("o", x, [1])` require float32 shape [1,1,2] and values [1,2].

## REQ-OPS-028: Pad

Prepend a column using zero fill by default.

**Acceptance.** For `pad("o", x, [0,1,0,0], 0.)` require float32 shape [1,3] and values [0,1,2]. Reject overflowing dimensions in builders and manually edited graphs.

## REQ-OPS-029: Where

Select from two broadcastable alternatives with a boolean mask.

**Acceptance.** For `where_select("o", mask, neg, y)` require float32 shape [1,2] and values [-1,2].

# `REQ-OPS-019`: Reduction and index contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-006"
- **Source:** "docs/specifications/operations.md / Opset 2 and docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-020", "REQ-OPS-021", "REQ-OPS-056", "REQ-OPS-057"]

## REQ-OPS-019: ReduceMean

Average the final axis and retain its position.

**Acceptance.** For `reduce_mean("o", x, [-1], true)` require float32 shape [1,1] and values [1.5].

## REQ-OPS-020: ReduceSum

Sum the final axis and retain its position.

**Acceptance.** For `reduce_sum("o", x, [-1], true)` require float32 shape [1,1] and values [3].

## REQ-OPS-021: ReduceMax

Take the maximum along the final axis.

**Acceptance.** For `reduce_max("o", x, [-1], true)` require float32 shape [1,1] and values [2].

## REQ-OPS-056: ReduceMin

Take the minimum along the final axis.

**Acceptance.** For `reduce_min("o", x, [-1], true)` require float32 shape [1,1] and values [1].

## REQ-OPS-057: ArgMax

Return a signed 64-bit index along the final axis.

**Acceptance.** For `argmax("o", x, -1, true)` require int64 shape [1,1] and values [1].

# `REQ-OPS-030`: Spatial operation contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-007"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-031", "REQ-OPS-032"]

## REQ-OPS-030: Conv2D

Apply a unit spatial kernel of weight two and a bias of two.

**Acceptance.** For `conv2d("o", image, kernel, Some(y), [1,1], [0;4], [1,1], 1)` require float32 shape [1,1,1,2] and values [4,6].

## REQ-OPS-031: MaxPool2D

Pool across the width of an NCHW image.

**Acceptance.** For `max_pool2d("o", image, [1,2], [1,2], [0;4])` require float32 shape [1,1,1,1] and values [2].

## REQ-OPS-032: AveragePool2D

Average the width and exclude padding from the divisor by default.

**Acceptance.** For `average_pool2d("o", image, [1,2], [1,2], [0;4])` require float32 shape [1,1,1,1] and values [1.5].

# `REQ-OPS-033`: Normalization operation contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-008"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-034", "REQ-OPS-035"]

## REQ-OPS-033: BatchNorm2D

Apply channel statistics and affine parameters each equal to two.

**Acceptance.** For `batch_norm2d("o", image, y, y, y, y, 1e-5)` require float32 shape [1,1,1,2] and values [0.58579,2].

## REQ-OPS-034: LayerNorm

Normalize the last axis then apply scale and bias [1,2].

**Acceptance.** For `layer_norm("o", x, [2], 1e-5, Some(xv), Some(xv))` require float32 shape [1,2] and values [0.00002,3.99996].

## REQ-OPS-035: RMSNorm

Normalize by root mean square then scale by [1,2].

**Acceptance.** For `rms_norm("o", x, [2], 1e-5, Some(xv))` require float32 shape [1,2] and values [0.6324543,2.529817].

# `REQ-OPS-036`: Comparison, logical, conversion and range contracts

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Replaces:** ["REQ-OPS-037", "REQ-OPS-038", "REQ-OPS-039", "REQ-OPS-040", "REQ-OPS-041", "REQ-OPS-042", "REQ-OPS-043", "REQ-OPS-044", "REQ-OPS-045"]

## REQ-OPS-036: Equal

Test equality after broadcasting.

**Acceptance.** For `compare("o", Equal, x, y)` require bool shape [1,2] and values [0,1].

## REQ-OPS-037: Less

Test strict less-than after broadcasting.

**Acceptance.** For `compare("o", Less, x, y)` require bool shape [1,2] and values [1,0].

## REQ-OPS-038: LessOrEqual

Include equality in the lower comparison.

**Acceptance.** For `compare("o", LessOrEqual, x, y)` require bool shape [1,2] and values [1,1].

## REQ-OPS-039: Greater

Test strict greater-than after broadcasting.

**Acceptance.** For `compare("o", Greater, y, x)` require bool shape [1,2] and values [1,0].

## REQ-OPS-040: GreaterOrEqual

Include equality in the upper comparison.

**Acceptance.** For `compare("o", GreaterOrEqual, y, x)` require bool shape [1,2] and values [1,1].

## REQ-OPS-041: Not

Invert boolean values.

**Acceptance.** For `logical_not("o", mask)` require bool shape [2] and values [0,1].

## REQ-OPS-042: And

Require both boolean inputs to be true.

**Acceptance.** For `logical_and("o", mask, other)` require bool shape [2] and values [0,0].

## REQ-OPS-043: Or

Accept either true boolean input.

**Acceptance.** For `logical_or("o", mask, other)` require bool shape [2] and values [1,1].

## REQ-OPS-044: Cast

Convert to the dtype named by the target attribute.

**Acceptance.** For `cast("o", x, DType::Int64)` require int64 shape [1,2] and values [1,2].

## REQ-OPS-045: Range

Step from one toward the exclusive limit six by two.

**Acceptance.** For `range("o", 1., 6., 2., DType::Int64)` require int64 shape [3] and values [1,3,5]. Require exact integer attributes beyond 2^53 and at both i64 limits, signed steps, empty ranges and rejection of overflowing lengths or fractional integer attributes. Compile both Rust modes.

# `REQ-OPS-059`: Spatial validation boundaries

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-007"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Integration"
- **Replaces:** ["REQ-OPS-060"]

## REQ-OPS-059: Reject oversized windows

Reject convolution and pooling windows larger than a padded spatial axis without arithmetic overflow.

**Acceptance.** Accept a 2×2 window on a 2×2 image. Reject 3×2 and 2×3 kernels for both pool types, and a 2×2 convolution dilated beyond the image. Check construction and graph validation separately.

## REQ-OPS-060: Partition convolution channels

Every group must receive the same number of output channels.

**Acceptance.** With four input channels and two groups, validate four filters. Reject three filters during graph validation even when the result descriptor also declares three output channels.

# `REQ-OPS-061`: Reverse slicing at the signed limit

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Reference"

Slice must accept the full range of negative steps.

**Acceptance.** Slice [1,2,3] from −1 with both end and step equal to −2⁶³. Validate a length of one and return [3].
