//! Runtime-size forms of the shape-dependent kernels for dynamic sessions.
//!
//! Extents, strides and widths are launch arguments, so a new shape reuses the
//! compiled kernel. Only choices whose number depends on the model stay
//! compile-time. Index arithmetic and accumulation order equal the
//! compile-time kernels in `kernels`, so both forms give bit-equal results.
use cubecl::prelude::*;

use crate::kernels::BinaryOp;

#[cube]
fn batch_offset(
    batch: usize,
    inner: usize,
    #[comptime] split: bool,
    outer_stride: usize,
    inner_stride: usize,
) -> usize {
    if split {
        batch / inner * outer_stride + batch % inner * inner_stride
    } else {
        batch * inner_stride
    }
}

/// Shared body of both MatMul forms. Row limits are resolved before the
/// inner loop: rows past the end repeat the last row and are never written.
#[cube]
#[allow(clippy::too_many_arguments)]
fn matmul_body(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    inner: usize,
    x_outer: usize,
    x_inner: usize,
    w_outer: usize,
    w_inner: usize,
    #[comptime] split: bool,
    #[comptime] rows: usize,
    #[comptime] fused: bool,
) {
    let i = ABSOLUTE_POS;
    let groups = m.div_ceil(rows);
    if i < y.len() / (m * n) * groups * n {
        let batch = i / (groups * n);
        let row = ((i / n) % groups) * rows;
        let col = i % n;
        let x_base = batch_offset(batch, inner, split, x_outer, x_inner);
        let w_base = batch_offset(batch, inner, split, w_outer, w_inner);
        let mut acc = Array::<f32>::new(rows);
        let mut starts = Array::<usize>::new(rows);
        #[unroll]
        for r in 0..rows {
            acc[r] = 0.0;
            starts[r] = x_base + usize::min(row + r, m - 1) * k;
        }
        for j in 0..k {
            let weight = w[w_base + j * n + col];
            #[unroll]
            for r in 0..rows {
                acc[r] += x[starts[r] + j] * weight;
            }
        }
        #[unroll]
        for r in 0..rows {
            if row + r < m {
                let mut value = acc[r];
                if fused {
                    value += bias[col];
                    // NaN is not positive and becomes zero, as in `relu`.
                    let positive = value > 0.0;
                    if !positive {
                        value = 0.0;
                    }
                }
                y[(batch * m + row + r) * n + col] = value;
            }
        }
    }
}

/// MatMul with variable K and N.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
// links: DES-CUBECL-008
// satisfies: REQ-CUBECL-016
pub fn matmul(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    m: usize,
    k: usize,
    n: usize,
    inner: usize,
    x_outer: usize,
    x_inner: usize,
    w_outer: usize,
    w_inner: usize,
    #[comptime] split: bool,
    #[comptime] rows: usize,
    #[comptime] fused: bool,
) {
    matmul_body(
        x, w, bias, y, m, k, n, inner, x_outer, x_inner, w_outer, w_inner, split, rows, fused,
    );
}

/// MatMul whose K and N the model fixes, for example by a weight matrix.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
// links: DES-CUBECL-008
// satisfies: REQ-CUBECL-016
pub fn matmul_model(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    m: usize,
    #[comptime] k: usize,
    #[comptime] n: usize,
    inner: usize,
    x_outer: usize,
    x_inner: usize,
    w_outer: usize,
    w_inner: usize,
    #[comptime] split: bool,
    #[comptime] rows: usize,
    #[comptime] fused: bool,
) {
    matmul_body(
        x, w, bias, y, m, k, n, inner, x_outer, x_inner, w_outer, w_inner, split, rows, fused,
    );
}

/// Quotient of `n` by an inner axis extent `d >= 2`, by multiplication with
/// precomputed constants (Granlund and Montgomery). Exact for every 32-bit `n`.
/// A power of two has no multiplier and shifts only; the branch is uniform.
#[cube]
fn quotient(n: usize, magic: usize, shift: usize) -> usize {
    let mut q = n >> shift;
    if magic != 0 {
        let t = usize::mul_hi(n, magic);
        q = (t + ((n - t) >> 1)) >> shift;
    }
    q
}

/// Offsets of a flat output index in up to two operands. Axes are collapsed
/// on the host, innermost first; the outermost axis needs no modulo because
/// every index lies inside the output. A dense operand reads index `i`.
#[cube]
#[allow(clippy::too_many_arguments)]
fn offsets(
    i: usize,
    dims: &Sequence<usize>,
    magic: &Sequence<usize>,
    shift: &Sequence<usize>,
    x_stride: &Sequence<usize>,
    z_stride: &Sequence<usize>,
    #[comptime] rank: usize,
    #[comptime] dense: (bool, bool),
) -> (usize, usize) {
    let (x_dense, z_dense) = dense;
    let mut remaining = i;
    let mut x = 0usize;
    let mut z = 0usize;
    if comptime!(!(x_dense && z_dense)) {
        #[unroll]
        for axis in 0..rank {
            if axis + 1 == rank {
                if !x_dense {
                    x += remaining * x_stride[axis];
                }
                if !z_dense {
                    z += remaining * z_stride[axis];
                }
            } else {
                let q = quotient(remaining, magic[axis], shift[axis]);
                let r = remaining - q * dims[axis];
                if !x_dense {
                    x += r * x_stride[axis];
                }
                if !z_dense {
                    z += r * z_stride[axis];
                }
                remaining = q;
            }
        }
    }
    if x_dense {
        x = i;
    }
    if z_dense {
        z = i;
    }
    (x, z)
}

/// Each invocation computes `group` consecutive outputs. A group of four
/// requires an innermost extent divisible by four, so it never crosses an axis.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
// links: DES-CUBECL-008
// satisfies: REQ-CUBECL-016
pub fn binary(
    x: &[f32],
    z: &[f32],
    y: &mut [f32],
    dims: Sequence<usize>,
    magic: Sequence<usize>,
    shift: Sequence<usize>,
    x_stride: Sequence<usize>,
    z_stride: Sequence<usize>,
    #[comptime] rank: usize,
    #[comptime] dense: (bool, bool),
    #[comptime] group: usize,
    #[comptime] op: BinaryOp,
) {
    let first = ABSOLUTE_POS * group;
    if first < y.len() {
        let (xo, zo) = offsets(
            first, &dims, &magic, &shift, &x_stride, &z_stride, rank, dense,
        );
        #[unroll]
        for v in 0..group {
            let mut a = x[xo];
            let mut b = z[zo];
            if comptime!(group > 1) {
                a = x[xo + v * x_stride[0]];
                b = z[zo + v * z_stride[0]];
            }
            let i = first + v;
            if comptime!(op == BinaryOp::Mul) {
                y[i] = a * b;
            } else if comptime!(op == BinaryOp::Div) {
                y[i] = a / b;
            } else {
                y[i] = a + b;
            }
        }
    }
}

#[cube(launch_unchecked)]
pub fn remap(
    x: &[f32],
    y: &mut [f32],
    dims: Sequence<usize>,
    magic: Sequence<usize>,
    shift: Sequence<usize>,
    stride: Sequence<usize>,
    #[comptime] rank: usize,
) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let (offset, _) = offsets(
            i,
            &dims,
            &magic,
            &shift,
            &stride,
            &stride,
            rank,
            (false, true),
        );
        y[i] = x[offset];
    }
}

#[cube(launch_unchecked)]
pub fn softmax(x: &[f32], y: &mut [f32], width: usize) {
    let row = ABSOLUTE_POS;
    if row < y.len() / width {
        let base = row * width;
        let mut maximum = x[base];
        for j in 1..width {
            maximum = f32::max(maximum, x[base + j]);
        }
        let mut sum = 0.0f32;
        for j in 0..width {
            let exp = (x[base + j] - maximum).exp();
            y[base + j] = exp;
            sum += exp;
        }
        for j in 0..width {
            y[base + j] /= sum;
        }
    }
}

/// Lane sum in the order of `kernels::lane_sum`, with a runtime width. Lane
/// `j % 8` receives element `j` in increasing order; groups of sixteen keep
/// the lane index static.
#[cube]
fn lane_sum(x: &[f32], base: usize, mean: f32, width: usize, #[comptime] squared: bool) -> f32 {
    let mut lanes = Array::<f32>::new(8usize);
    #[unroll]
    for r in 0..8 {
        lanes[r] = 0.0;
    }
    let groups = width / 16;
    for g in 0..groups {
        #[unroll]
        for r in 0..16 {
            let value = x[base + g * 16 + r];
            if squared {
                lanes[r % 8] += (value - mean) * (value - mean);
            } else {
                lanes[r % 8] += value;
            }
        }
    }
    #[unroll]
    for r in 0..16 {
        if groups * 16 + r < width {
            let value = x[base + groups * 16 + r];
            if squared {
                lanes[r % 8] += (value - mean) * (value - mean);
            } else {
                lanes[r % 8] += value;
            }
        }
    }
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

#[cube]
#[allow(clippy::too_many_arguments)]
fn normalize_one(
    x: &[f32],
    scale: &[f32],
    bias: &[f32],
    y: &mut [f32],
    base: usize,
    j: usize,
    mean: f32,
    inverse: f32,
    #[comptime] scaled: bool,
    #[comptime] biased: bool,
) {
    let mut value = (x[base + j] - mean) * inverse;
    if scaled {
        value *= scale[j];
    }
    if biased {
        value += bias[j];
    }
    y[base + j] = value;
}

#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
// links: DES-CUBECL-008
// satisfies: REQ-CUBECL-016
pub fn layer_norm(
    x: &[f32],
    scale: &[f32],
    bias: &[f32],
    y: &mut [f32],
    epsilon: f32,
    width: usize,
    #[comptime] scaled: bool,
    #[comptime] biased: bool,
) {
    let row = ABSOLUTE_POS;
    if row < y.len() / width {
        let base = row * width;
        let mean = lane_sum(x, base, 0.0, width, false) / width as f32;
        let variance = lane_sum(x, base, mean, width, true) / width as f32;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        let groups = width / 8;
        for g in 0..groups {
            #[unroll]
            for r in 0..8 {
                normalize_one(
                    x,
                    scale,
                    bias,
                    y,
                    base,
                    g * 8 + r,
                    mean,
                    inverse,
                    scaled,
                    biased,
                );
            }
        }
        #[unroll]
        for r in 0..8 {
            if groups * 8 + r < width {
                normalize_one(
                    x,
                    scale,
                    bias,
                    y,
                    base,
                    groups * 8 + r,
                    mean,
                    inverse,
                    scaled,
                    biased,
                );
            }
        }
    }
}

/// Four values per vector of `layer_norm_vector`.
type Four = Vector<f32, Const<4>>;

/// Lane sum of `kernels::lane_sum` over a row of `vectors` vectors of four
/// values. Element `j` still goes to lane `j % 8` in increasing order; a group
/// of four vectors keeps every lane index static.
#[cube]
fn vector_lane_sum(
    x: &[Four],
    base: usize,
    mean: f32,
    vectors: usize,
    #[comptime] squared: bool,
) -> f32 {
    let mut lanes = Array::<f32>::new(8usize);
    #[unroll]
    for r in 0..8 {
        lanes[r] = 0.0;
    }
    let groups = vectors / 4;
    for g in 0..groups {
        #[unroll]
        for v in 0..4 {
            let values = x[base + g * 4 + v];
            #[unroll]
            for e in 0..4 {
                let value = values.extract(e);
                if squared {
                    lanes[(v * 4 + e) % 8] += (value - mean) * (value - mean);
                } else {
                    lanes[(v * 4 + e) % 8] += value;
                }
            }
        }
    }
    #[unroll]
    for v in 0..4 {
        if groups * 4 + v < vectors {
            let values = x[base + groups * 4 + v];
            #[unroll]
            for e in 0..4 {
                let value = values.extract(e);
                if squared {
                    lanes[(v * 4 + e) % 8] += (value - mean) * (value - mean);
                } else {
                    lanes[(v * 4 + e) % 8] += value;
                }
            }
        }
    }
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

/// `layer_norm` for widths that are a multiple of four: every row starts on
/// a vector boundary, so rows are read and written as whole vectors.
/// `vectors` is the width divided by four. Element arithmetic equals
/// `layer_norm`.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
// links: DES-CUBECL-008
// satisfies: REQ-CUBECL-016
pub fn layer_norm_vector(
    x: &[Four],
    scale: &[Four],
    bias: &[Four],
    y: &mut [Four],
    epsilon: f32,
    vectors: usize,
    #[comptime] scaled: bool,
    #[comptime] biased: bool,
) {
    let row = ABSOLUTE_POS;
    if row < y.len() / vectors {
        let base = row * vectors;
        let width = (vectors * 4) as f32;
        let mean = vector_lane_sum(x, base, 0.0, vectors, false) / width;
        let variance = vector_lane_sum(x, base, mean, vectors, true) / width;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        for j in 0..vectors {
            let mut value = (x[base + j] - Four::new(mean)) * Four::new(inverse);
            if scaled {
                value *= scale[j];
            }
            if biased {
                value += bias[j];
            }
            y[base + j] = value;
        }
    }
}

/// Add `extent` elements from `start` with `step` to `sum`, in order. Groups
/// of eight are unrolled; the order of the additions is unchanged.
#[cube]
fn add_run(x: &[f32], sum: f32, start: usize, extent: usize, step: usize) -> f32 {
    let mut total = sum;
    let groups = extent / 8;
    for g in 0..groups {
        let p = start + g * 8 * step;
        #[unroll]
        for r in 0..8 {
            total += x[p + r * step];
        }
    }
    #[unroll]
    for r in 0..8 {
        let j = groups * 8 + r;
        if j < extent {
            total += x[start + j * step];
        }
    }
    total
}

/// Kept axes address the first element like `offsets`. Reduced axes are
/// collapsed on the host and walked in nested loops, outermost first: the
/// order of the flat index in `kernels::reduce`, without its divisions.
#[allow(clippy::too_many_arguments)]
#[cube(launch_unchecked)]
// links: DES-CUBECL-008
// satisfies: REQ-CUBECL-016
pub fn reduce(
    x: &[f32],
    y: &mut [f32],
    dims: Sequence<usize>,
    magic: Sequence<usize>,
    shift: Sequence<usize>,
    stride: Sequence<usize>,
    extent: Sequence<usize>,
    step: Sequence<usize>,
    count: usize,
    #[comptime] rank: usize,
    #[comptime] levels: usize,
    #[comptime] mean: bool,
) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let (base, _) = offsets(
            i,
            &dims,
            &magic,
            &shift,
            &stride,
            &stride,
            rank,
            (false, true),
        );
        let mut sum = 0.0f32;
        if comptime!(levels == 0) {
            sum += x[base];
        } else if comptime!(levels == 1) {
            sum = add_run(x, sum, base, extent[0], step[0]);
        } else if comptime!(levels == 2) {
            for a in 0..extent[0] {
                sum = add_run(x, sum, base + a * step[0], extent[1], step[1]);
            }
        } else if comptime!(levels == 3) {
            for a in 0..extent[0] {
                let pa = base + a * step[0];
                for b in 0..extent[1] {
                    sum = add_run(x, sum, pa + b * step[1], extent[2], step[2]);
                }
            }
        } else {
            for a in 0..extent[0] {
                let pa = base + a * step[0];
                for b in 0..extent[1] {
                    let pb = pa + b * step[1];
                    for c in 0..extent[2] {
                        sum = add_run(x, sum, pb + c * step[2], extent[3], step[3]);
                    }
                }
            }
        }
        if mean {
            y[i] = sum / count as f32;
        } else {
            y[i] = sum;
        }
    }
}
