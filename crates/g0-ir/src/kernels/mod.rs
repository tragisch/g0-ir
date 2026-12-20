//! Dependency-free FP32 and FP64 reference kernels.
//!
//! These files are the single source of truth for G0-IR's floating-point
//! numerics. The reference executor and the optimizer's constant folding call
//! them directly, and the Rust emitter embeds its source verbatim into generated
//! code. It must therefore use only `std` and must not refer to other G0-IR
//! modules.
//!
//! All tensors are flat row-major buffers. Arithmetic kernels are generic over
//! [`Float`] (`f32` and `f64`). MatMul and Conv2D multiply in the tensor's
//! precision and accumulate in `f64`. Data-movement kernels (expand, transpose,
//! concat, gather, slice, pad, where) are generic over any `Copy` element so
//! they also move `i64` and `bool` tensors. Shapes and attributes are expected
//! to be structurally valid; the callers validate them first.

// Keep one kernel namespace so the emitter can embed the same implementation
// with no external module files in the generated standalone Rust program.
include!("float.rs");
include!("indexing.rs");
include!("elementwise.rs");
include!("matmul.rs");
include!("reductions.rs");
include!("shape.rs");
include!("convolution.rs");
include!("matmul_tiles.rs");
include!("convolution_naive.rs");
include!("pooling.rs");
include!("normalization.rs");
include!("quantization.rs");
