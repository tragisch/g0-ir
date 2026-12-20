+++
product_id: "G0-IR",
+++

# Reference execution and numerical semantics

# `DES-NUM-001`: Half-precision conversion and storage boundaries

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/halfprec.rs and crates/g0-ir/src/halfprec.rs / conversions"
- **Replaces:** ["DES-NUM-002"]

## DES-NUM-001: Bias the discarded bits by retained parity

For finite float32 values, add 0x7fff plus the low bit of the retained half before truncating. At a tie only odd retained halves carry. Review both directions independently of the executor.

## DES-NUM-002: Round at storage boundaries

Round float32 to the declared 16-bit grid at binding and after each producing node, including reused buffers. Use retained parity to resolve ties. A round trip preserves NaN class even when conversion changes its payload.

# `DES-NUM-003`: Logical types and representation-specific arithmetic

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md / Typing Rules"
- **Replaces:** ["DES-NUM-004"]

## DES-NUM-003: Select precision per arithmetic node

Dispatch the generic kernel by the input buffer type. Preserve f64 through intermediate nodes. The float convenience interface can narrow outputs and is unsuitable for a double precision oracle.

## DES-NUM-004: Distinguish logical width from storage

Store signed integers in i64 buffers. Both execution paths select wrapping operations by logical dtype. For int32, narrow the operands and sign-extend each result before any subsequent operation. Compare typed values and use explicit casts at conversion boundaries.

# `DES-NUM-005`: Handle exceptional values per operation

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md / Opset 5"

Keep separate kernels for pointwise and reduction extrema. Check lane occupancy for reductions lacking an identity. Track first maxima in axis order and normalize signed Gather indices before indexing.

# `DES-NUM-006`: Numerical accumulation and independent output partitions

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/kernels/matmul_tiles.rs and src/kernels/convolution_naive.rs and crates/g0-ir/src/emitters/rust/helpers/matmul.rs and crates/g0-ir/src/kernels/"
- **Replaces:** ["DES-NUM-007"]

## DES-NUM-006: Widen only the rounded product

The tiled kernel starts from the output buffer, initialized to zero for MatMul or to the channel bias for Conv2D. The grouped and dilated loop initializes its accumulator directly. Both multiply in the operand type, widen each product and add in contraction order in float64. Convert the completed sum once. This separates rounding of the product from rounding of the output.

## DES-NUM-007: Partition outputs without splitting sums

Each packed panel supplies 32 consecutive result columns. Large single-image im2col convolutions divide whole output channels among at most four workers, including the caller. Align channel chunks to the row tile and size the last chunk from its actual length. Every worker consumes the full contraction in the original order. A single worker uses the same arithmetic.

# `DES-NUM-008`: Apply statistics within each lane or window

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md / Opset 2"

Subtract the lane maximum before exponentiation and zero only fully masked lanes. BatchNorm uses supplied channel statistics. LayerNorm uses centered population variance and RMSNorm uses the raw second moment. Apply epsilon under the square root. Restrict dilated filter taps to the current group. Skip padding for maxima and use the full kernel area only when requested for averages.

The tests derive expected float64 values from probability ratios, scalar square roots and explicit windows. Check the executor and each compiled Rust variant separately with absolute error at most `1e-14 × max(1, |expected|)`. No production kernel supplies the expected values.

# `DES-NUM-009`: Bound the error function approximation

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md / Opset 3"

Check the float32 approximation against a float64 Taylor series through magnitude three and a continued fraction for the complementary tail beyond it. Use tabulated double precision values for both signs to test the separate float64 approximation.

# `DES-EXE-001`: Bind into per-call value slots

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"

Map names or positions to IDs. Validate cardinality, flat length, storage variant and integer range, then check every input slot. Keep conversions and writes local to the call.

# `DES-EXE-002`: Retain observable values

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Observable Values"

Cache the dependency order and last uses after validation. Reuse this schedule across calls and release intermediates after their last consumer. Copy earlier duplicate results and transfer the final occurrence. Read shapes in graph output order.

# `DES-EXE-003`: Separate construction and weight access

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"

Validate the graph and reference profile before scheduling. Require a resolver for external weights but defer reads until execution. Check returned byte counts before decoding and preserve value identity on errors.

## Execution cost

Graph preparation computes the dependency schedule once. Each execution binds inputs, dispatches nodes and manages runtime values. Review these invariants and the numerical contracts independently of elapsed time. The [normalized benchmarks](../../benchmarks/README.md) measure the executor against a static schedule using shared kernels and prepared graph storage. Timing ratios and durations are informative evidence.

## Kernel implementation

Large single-image im2col convolutions can split independent output channels
across up to four threads without changing the order of the products.

For large single-row float32 products the emitter packs a private constant right
operand in panels of 32 columns at generation time. Both dimensions must be at
least 64 and the width must be divisible by 32. Shared and returned matrices
retain their original layout. Each result accumulates in the original order.
