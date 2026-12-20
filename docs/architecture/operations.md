+++
product_id: "G0-IR",
+++

# Operation contracts

# `DES-OPS-001`: Source declarations

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Input registers an ordered port. Constant stores an optional payload on the result. Both create a named source without incoming edges.

# `DES-OPS-002`: Elementwise mapping

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Copy a unary descriptor or broadcast equal-typed operands from the last axis. Validate the rebuilt shape before selecting arithmetic kernels. Check GELU mode and clip bounds separately.

# `DES-OPS-003`: Matrix products

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Match contraction dimensions and broadcast leading axes. Promote to opset 2 if either operand has a batch dimension. Result axes end with left rows and right columns.

# `DES-OPS-004`: Axis normalization

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Normalize signed axes against input rank. Default to the last axis. Preserve shape and dtype, with the fully masked case handled before dividing by the exponential sum.

# `DES-OPS-005`: Shape and selection

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

The builder computes static dimensions. Validation reconstructs them from input ranks, axes, indices and target descriptors. Preserve data dtype through indexing, padding and selection. Check boolean selectors and integer indices separately.

For a reversed slice, clamp endpoints before computing the distance and divide by the unsigned stride magnitude. This includes the most negative signed stride.

# `DES-OPS-006`: Reductions

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Normalize axes before checking uniqueness. Keep reduced positions as singleton dimensions by default. ArgMax writes int64 indices and requires a nonempty selected axis.

# `DES-OPS-007`: Spatial kernels

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Derive NCHW extents from kernel, stride, dilation and padding. Average pooling reads the optional boolean count_include_pad, defaulting to false. Include it in the public attribute list so a profile can limit explicit settings.

The builder and validator share checked window arithmetic. Subtract the effective kernel only if it fits. Check channel divisibility before constructing groups or running the convolution.

# `DES-OPS-008`: Normalization parameters

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Check channels or the normalized suffix and validate positive epsilon. LayerNorm consumes input, optional scale and optional bias. A fourth operand has no execution semantics and must fail arity validation. RMSNorm has no bias.

# `DES-OPS-009`: Boolean results and conversions

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md and crates/g0-ir/src/validation"

Produce boolean results for broadcast comparisons and logical operations. Cast preserves shape and uses the named destination type. Range derives its vector length from the half-open interval and signed step.
