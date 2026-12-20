+++
product_id: "G0-IR",
+++

# Reference execution and numerical semantics

Numerical semantics and input/output execution contracts. See the [reference
design](../architecture/reference.md) for the corresponding implementation.

# `REQ-NUM-001`: Half-precision representation and rounding

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-001"
- **Source:** "docs/specifications/graph.md / 16-Bit Float Execution & Conformance Corpus and crates/g0-ir/src/halfprec.rs / conversions"
- **Method:** "Unit"
- **Backend:** "Reference"
- **Replaces:** ["REQ-NUM-002", "REQ-NUM-003"]

## REQ-NUM-001: Round bfloat16 ties to even

The reference conversion must resolve halfway values in both directions to avoid a systematic bias.

**Acceptance.** Round 1 + 2⁻⁸ to 1 and 1 + 3 × 2⁻⁸ to 1 + 2⁻⁶ when converting to bfloat16 and back to float32.

## REQ-NUM-002: Binary16 conversion boundaries

Binary16 preserves representable values and rounds halfway cases to even.

**Acceptance.** Round-trip all 65536 patterns, preserving NaN by class. Check the smallest subnormal, zero and unit ties, the finite maximum and overflow.

## REQ-NUM-003: Bfloat16 conversion coverage

The reduced mantissa must retain every representable non-NaN bit pattern.

**Acceptance.** Round-trip all 65536 patterns including signed zeros and both infinities. Require NaNs to remain NaNs.

# `REQ-NUM-004`: Round at every half precision boundary

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-001"
- **Source:** "docs/specifications/graph.md / 16-Bit Float Execution & Conformance Corpus"
- **Method:** "Reference"
- **Backend:** "Reference"

The reference executor must round half precision inputs and every node result to the declared format using nearest-even rounding.

**Acceptance.** For both formats add half an ulp twice starting with an input halfway above one. Expect one at the input and after each addition. Compare a dense graph with a separately stepped calculation.

# `REQ-NUM-005`: Preserve double precision

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-003"
- **Source:** "docs/specifications/operations.md / Typing Rules"
- **Method:** "Reference"
- **Backend:** "Reference"

Float64 arithmetic must retain small increments lost in float32.

**Acceptance.** Check (1 + 1e-12) − 1 against 1e-12 with absolute error below 2.31e-16 and compare a two-row arithmetic graph with a direct f64 calculation.

# `REQ-NUM-006`: Wrap integer arithmetic at the declared width

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-003"
- **Source:** "docs/specifications/operations.md / Typing Rules"
- **Method:** "Differential"
- **Backend:** "Reference and Rust"

Signed add, subtract and multiply must wrap at 32 or 64 bits regardless of the buffer width.

**Acceptance.** For each width require MAX + 1 = MIN, MIN − 1 = MAX and MAX × MAX = 1 in the executor and compiled Rust. For [MAX, MIN, MAX] and [1, 1, MAX], compare the nine results in sum, difference and product order with fixed integers.

# `REQ-NUM-007`: Preserve integer and boolean roles

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-003"
- **Source:** "docs/specifications/operations.md / Typing Rules"
- **Method:** "Integration"
- **Backend:** "Reference and Rust"

Logical operations and data movement must preserve typed values.

**Acceptance.** Check a broadcast comparison and boolean composition, a transposed integer pipeline and padded boolean selection against exact vectors.

# `REQ-NUM-008`: Convert special values and narrow integers

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-003"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Integration"
- **Backend:** "Reference and Rust"

Cast truncates toward zero, saturates to int64 and wraps when narrowing to int32. Boolean conversion tests for nonzero.

**Acceptance.** Check both infinities, signed zero, NaN and a negative fraction. Require NaN to become zero as int64 and true as bool. Check int32 narrowing and boolean conversion back to float.

# `REQ-NUM-009`: Propagate NaN through pointwise operations

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-005"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Golden"
- **Backend:** "Reference and Rust"

Pointwise Min, Max and Clip preserve NaN while one raised to a NaN exponent yields one.

**Acceptance.** Check classifications and finite values in broadcast Pow, Min, Max and bounded and unbounded Clip in the executor and emitted Rust.

# `REQ-NUM-010`: First maximum wins

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-005"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Integration"
- **Backend:** "Reference and Rust"

ArgMax treats NaN as greater than finite inputs and keeps the first maximum.

**Acceptance.** For two rows containing a tied maximum and a leading NaN require row indices [1,0] and column indices [1,0,1].

# `REQ-NUM-011`: Reduction boundary semantics

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-005"
- **Source:** "crates/g0-ir/src/kernels/reductions.rs / reduce and docs/specifications/operations.md / Opset 5"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Replaces:** ["REQ-NUM-012"]

## REQ-NUM-011: Empty reductions

Only summation defines a result for a lane with no elements. Reject undefined lanes during structural validation; an empty output has no lanes to reduce.

**Acceptance.** Reduce the last axis of [2,0]. Expect two zeros for Sum and reject Mean, Min and Max in validation, executor construction and both Rust emission modes. Accept empty outputs for [0,0].

## REQ-NUM-012: Ignore NaN in extrema reductions

Reduction extrema select numeric observations when present.

**Acceptance.** Reduce [NaN,3,-4,NaN] and require minimum -4 and maximum 3.

# `REQ-NUM-013`: Gather index boundaries

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-005"
- **Source:** "docs/specifications/operations.md / Typing Rules"
- **Method:** "Integration"
- **Backend:** "Reference"

A negative index counts backwards from the selected axis length.

**Acceptance.** For length three check rows 2 and -3, and require InvalidIndices for 3 and -4.

# `REQ-NUM-014`: Float32 inference scores

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-003"
- **Source:** "crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json"
- **Method:** "Golden"
- **Backend:** "Reference"

The reference MLP defines fixed float32 scores for a known input.

**Acceptance.** Run [1,2] and compare both outputs with [0.8859476,0.1140524] at absolute error below 1e-6.

# `REQ-NUM-015`: Float32 matrix and convolution accumulation

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-006"
- **Source:** "docs/specifications/graph.md / Matrix products and convolution"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"
- **Replaces:** ["REQ-NUM-017", "REQ-NUM-018"]

## REQ-NUM-015: Float32 matrix products

MatMul must multiply in float32, accumulate the rounded products in float64 in contraction order and convert the result once.

**Acceptance.** Check plain and batched matrices in the executor and compiled Rust. Enclose a row-by-column factor between opposite powers of two (2²⁴) and cancel the rounded square of 4097 with −16785408. Every entry must equal the factor. Compare compiled serial and two-worker products bitwise with a scalar rounded-product sum.

## REQ-NUM-017: Float32 convolution rounding

Conv2D must accumulate float32 products in float64 and round once at output, including grouped and dilated cases.

**Acceptance.** Compare every bit of a padded, strided convolution with and without bias against a scalar loop. Check cancellation across grouped and dilated paths and in compiled Rust.

## REQ-NUM-018: Convolution bias order

Initialize the float64 sum with the channel bias before adding products.

**Acceptance.** With unit bias and cancelling terms at 2⁵⁴ and 2²⁴, require [0, 2] for im2col and the dilated loop in the executor and both Rust emission modes. Adding bias last would give [1, 2].

# `REQ-NUM-016`: Packed matrix columns

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-006"
- **Source:** "docs/specifications/graph.md / Matrix products and convolution"
- **Method:** "Reference"
- **Backend:** "Rust"

Packing a private constant for single-row MatMul must preserve the order and precision of all output columns.

**Acceptance.** Confirm that compiled Rust selects the packed helper for a 1×64 by 64×96 product. Check the three panels against the independently expected sequence 1 through 96.

# `REQ-NUM-019`: Parallel convolution order

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-006"
- **Source:** "docs/specifications/graph.md / Matrix products and convolution"
- **Method:** "Reference"
- **Backend:** "Reference"

Splitting a single image across output channels must preserve every result and the product order within each sum.

**Acceptance.** Check all 19 channels and 900 positions for a 257-channel input above the parallel threshold. The first position loses its small term before cancellation at 2⁶⁰ and must be zero. All others retain the one-based output channel number. Force one and two workers for single-image and multi-image convolution, comparing every bit with an independent scalar sum. The normal entry point still selects the host worker count.

# `REQ-NUM-020`: Float64 matrix and convolution products

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-006"
- **Source:** "docs/specifications/graph.md / Matrix products and convolution"
- **Method:** "Reference"
- **Backend:** "Reference"

Double precision MatMul and Conv2D kernels must preserve the low bits of float64 products.

**Acceptance.** Require 4097² − 16785408 to equal exactly one for MatMul, im2col and dilated Conv2D. Narrowing the product to float32 would give zero.

# `REQ-NUM-021`: Stable softmax lanes

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-008"
- **Source:** "docs/specifications/operations.md / Opset 4"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"

Softmax must preserve logit differences after large shifts. MaskedSoftmax must zero a lane only when all its entries match the mask.

**Acceptance.** On axis zero, unit gaps near +1000 and −1000 give odds of 1 to e. Check partially masked, fully masked and equal unmasked pairs. Compare float64 executor and both compiled Rust variants to independent values within `1e-14 × max(1, |expected|)`.

# `REQ-NUM-022`: Normalization statistics

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-008"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"

BatchNorm2D, LayerNorm and RMSNorm must apply their own statistics before the affine transform.

**Acceptance.** For [3,5] and [4,4] with epsilon three, check batch divisors 2 and 3, layer divisors 2 and √3, and RMS divisors √20 and √19 with nonuniform scales. Compare float64 executor and both compiled Rust variants to independent values within `1e-14 × max(1, |expected|)`.

# `REQ-NUM-023`: Grouped windows and padding

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-008"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"

Dilated Conv2D must keep groups separate. Pooling must apply the selected padding semantics.

**Acceptance.** Check two biased filters at dilation two with left padding. Verify every convolution, maximum and average, including a negative border and both average divisors. Compare float64 executor and both compiled Rust variants to independent values within `1e-14 × max(1, |expected|)`.

# `REQ-NUM-024`: Error function accuracy

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Reference"
- **Backend:** "Reference"

Erf must meet the error bound for each tested precision.

**Acceptance.** Check 6001 float32 samples across [−6,6] with absolute error below 3e−7. Check signed float64 table values within 2e−15, saturation and NaN.

# `REQ-EXE-001`: Input binding and validation

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-001"
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Replaces:** ["REQ-EXE-002", "REQ-EXE-003"]

## REQ-EXE-001: Bind float inputs by name or position

Named inputs may arrive in any order. Positional inputs follow the graph signature.

**Acceptance.** Add a broadcast row to two rows. Check both reversed named binding and positional binding against exact sums.

## REQ-EXE-002: Preserve typed inputs and convert convenience inputs

Typed calls preserve integer and boolean buffers. Float convenience calls accept integral indices and nonzero masks.

**Acceptance.** Compare reversed named and positional typed calls with a float call using -3 for true. Repeat with the original inputs after failed calls.

## REQ-EXE-003: Reject invalid input bindings

Every port needs a compatible value of the declared length.

**Acceptance.** Check count, unknown name, length, duplicate binding leaving a port missing, wrong typed variant, int32 overflow and fractional indices. Inspect the error variant and affected port where available.

# `REQ-EXE-004`: Output signature and liveness

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-002"
- **Source:** "docs/specifications/graph.md / Observable Values"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Replaces:** ["REQ-EXE-005"]

## REQ-EXE-004: Preserve output signature

Multi-output calls preserve positions and shapes. Single-output calls require exactly one result.

**Acceptance.** Check a scalar and vector signature with repeated positions, both shape accessors, float and typed results and rejection by single-output methods.

## REQ-EXE-005: Keep branches and repeated results live

Last-use reclamation must preserve shared operands and results for all callers.

**Acceptance.** Read a shared intermediate twice in one addition and on another branch. Require ordered outputs [[2,0],[4,0],[2,0]] on two consecutive runs.

# `REQ-EXE-006`: Execution profile and weight resolution

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-003"
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Replaces:** ["REQ-EXE-007"]

## REQ-EXE-006: Reject non-executable profiles

A structurally valid graph may exceed reference execution support.

**Acceptance.** Reject zero outputs, missing constant data, uint8 values, legacy quantization and Exp on int64 with their specific construction errors.

## REQ-EXE-007: Resolve external data on execution

Inline data belongs to the graph. External data requires a resolver and the declared byte count.

**Acceptance.** Check the inline constant, absent resolver, seven bytes for an eight-byte constant, successful little-endian loading and a missing file on the second call.

# `REQ-EXE-008`: Prepare a dependency schedule

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-002"
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"
- **Method:** "Integration"
- **Backend:** "Reference"

Every operation must run after its producers. The executor prepares and retains a dependency schedule for repeated calls.

**Acceptance.** Inspect the seven-node MLP schedule and require every operand producer to occur before its consumer. Execute twice, compare the scores and confirm that the exposed cached schedule retains its order and storage.
