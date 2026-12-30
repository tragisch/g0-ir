// The cube macro expands `f32::tanh` through this trait.
use cubecl::prelude::Tanh as _;
use cubecl::prelude::*;

/// Offset of one operand's matrix for a flat output batch index. An outer
/// stride exists only when the output has a real outer axis, so rank 2 and 3
/// keep the plain index without a division.
#[cube]
fn batch_offset(
    batch: usize,
    #[comptime] inner: usize,
    #[comptime] split: bool,
    #[comptime] stride: [usize; 2],
) -> usize {
    if split {
        batch / inner * stride[0] + batch % inner * stride[1]
    } else {
        batch * stride[1]
    }
}

#[cube(launch_unchecked)]
// links: DES-CUBECL-005
// links: DES-CUBECL-006
// satisfies: REQ-CUBECL-007
// satisfies: REQ-CUBECL-010
pub fn matmul(
    x: &[f32],
    w: &[f32],
    bias: &[f32],
    y: &mut [f32],
    #[comptime] m: usize,
    #[comptime] k: usize,
    #[comptime] n: usize,
    #[comptime] inner: usize,
    #[comptime] split: bool,
    #[comptime] x_batch: [usize; 2],
    #[comptime] w_batch: [usize; 2],
    #[comptime] rows: usize,
    #[comptime] fused: bool,
) {
    let i = ABSOLUTE_POS;
    let groups = m.div_ceil(rows);
    if i < y.len() / (m * n) * groups * n {
        let batch = i / (groups * n);
        let row = ((i / n) % groups) * rows;
        let col = i % n;
        let x_base = batch_offset(batch, inner, split, x_batch);
        let w_base = batch_offset(batch, inner, split, w_batch);
        let mut acc = Array::<f32>::new(rows);
        #[unroll]
        for r in 0..rows {
            acc[r] = 0.0;
        }
        for j in 0..k {
            let weight = w[w_base + j * n + col];
            #[unroll]
            for r in 0..rows {
                if row + r < m {
                    acc[r] += x[x_base + (row + r) * k + j] * weight;
                }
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

#[cube]
fn address(i: usize, #[comptime] dims: [usize; 4], #[comptime] stride: [usize; 4]) -> usize {
    let mut remaining = i;
    let mut offset = 0usize;
    #[unroll]
    for j in 0..4 {
        let axis = 3 - j;
        offset += (remaining % dims[axis]) * stride[axis];
        remaining /= dims[axis];
    }
    offset
}

/// Compile-time selector of the broadcast kernel.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum BinaryOp {
    Add,
    Mul,
    Div,
}

#[cube(launch_unchecked)]
// links: DES-CUBECL-006
// satisfies: REQ-CUBECL-011
pub fn binary(
    x: &[f32],
    z: &[f32],
    y: &mut [f32],
    #[comptime] dims: [usize; 4],
    #[comptime] x_stride: [usize; 4],
    #[comptime] z_stride: [usize; 4],
    #[comptime] op: BinaryOp,
) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let a = x[address(i, dims, x_stride)];
        let b = z[address(i, dims, z_stride)];
        if comptime!(op == BinaryOp::Mul) {
            y[i] = a * b;
        } else if comptime!(op == BinaryOp::Div) {
            y[i] = a / b;
        } else {
            y[i] = a + b;
        }
    }
}

/// ONNX `Relu`: negative values become zero, NaN stays NaN.
#[cube(launch_unchecked)]
pub fn relu_nan(x: &[f32], y: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let v = x[i];
        if v < 0.0 {
            y[i] = 0.0;
        } else {
            y[i] = v;
        }
    }
}

/// Tanh with exact saturation: |x| > 9 rounds to ±1 in f32, NaN stays NaN.
#[cube(launch_unchecked)]
pub fn tanh(x: &[f32], y: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let v = x[i];
        if v > 9.0 {
            y[i] = 1.0;
        } else if v < -9.0f32 {
            y[i] = -1.0f32;
        } else {
            y[i] = f32::tanh(v);
        }
    }
}

#[cube(launch_unchecked)]
pub fn relu(x: &[f32], y: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let v = x[i];
        if v > 0.0 {
            y[i] = v;
        } else {
            y[i] = 0.0;
        }
    }
}

#[cube(launch_unchecked)]
pub fn remap(
    x: &[f32],
    y: &mut [f32],
    #[comptime] dims: [usize; 4],
    #[comptime] stride: [usize; 4],
) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        y[i] = x[address(i, dims, stride)];
    }
}

#[cube(launch_unchecked)]
pub fn softmax(x: &[f32], y: &mut [f32], #[comptime] width: usize) {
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

/// Sum of a row, or of its squared distances from `mean`, in the eight
/// interleaved lanes and the final order of the reference executor. The same
/// order keeps rounding comparable for long and nearly constant rows.
#[cube]
fn lane_sum(
    x: &[f32],
    base: usize,
    mean: f32,
    #[comptime] width: usize,
    #[comptime] squared: bool,
) -> f32 {
    let mut lanes = Array::<f32>::new(8usize);
    #[unroll]
    for r in 0..8 {
        lanes[r] = 0.0;
    }
    for j in 0..width {
        let value = x[base + j];
        if squared {
            lanes[j % 8] += (value - mean) * (value - mean);
        } else {
            lanes[j % 8] += value;
        }
    }
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

/// Normalize one row per invocation. A missing scale or bias is never read;
/// its binding repeats the input.
#[cube(launch_unchecked)]
// links: DES-CUBECL-006
// satisfies: REQ-CUBECL-012
pub fn layer_norm(
    x: &[f32],
    scale: &[f32],
    bias: &[f32],
    y: &mut [f32],
    epsilon: f32,
    #[comptime] width: usize,
    #[comptime] scaled: bool,
    #[comptime] biased: bool,
) {
    let row = ABSOLUTE_POS;
    if row < y.len() / width {
        let base = row * width;
        let mean = lane_sum(x, base, 0.0, width, false) / width as f32;
        let variance = lane_sum(x, base, mean, width, true) / width as f32;
        let inverse = 1.0 / (variance + epsilon).sqrt();
        for j in 0..width {
            let mut value = (x[base + j] - mean) * inverse;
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

#[cube(launch_unchecked)]
pub fn reduce(
    x: &[f32],
    y: &mut [f32],
    #[comptime] kept: [usize; 4],
    #[comptime] reduced: [usize; 4],
    #[comptime] stride: [usize; 4],
    #[comptime] count: usize,
    #[comptime] mean: bool,
) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let base = address(i, kept, stride);
        let mut sum = 0.0f32;
        for j in 0..count {
            sum += x[base + address(j, reduced, stride)];
        }
        if mean {
            y[i] = sum / count as f32;
        } else {
            y[i] = sum;
        }
    }
}
