
#[inline]
fn g0_ir_add(
    left: &[f32],
    left_shape: &[usize],
    right: &[f32],
    right_shape: &[usize],
    output_shape: &[usize],
) -> Vec<f32> {
    let output_len: usize = output_shape.iter().product();
    if left_shape == right_shape {
        return left.iter().zip(right.iter()).map(|(&a, &b)| a + b).collect();
    }
    if right_shape.len() == 1 && output_shape.last().copied() == Some(right.len()) && left.len() == output_len {
        let n = right.len();
        let mut output = left.to_vec();
        for chunk in output.chunks_exact_mut(n) {
            for (o, &b) in chunk.iter_mut().zip(right.iter()) {
                *o += b;
            }
        }
        return output;
    }
    if left_shape.len() == 1 && output_shape.last().copied() == Some(left.len()) && right.len() == output_len {
        let n = left.len();
        let mut output = right.to_vec();
        for chunk in output.chunks_exact_mut(n) {
            for (o, &a) in chunk.iter_mut().zip(left.iter()) {
                *o += a;
            }
        }
        return output;
    }

    let rank = output_shape.len();
    let mut left_strides = vec![0usize; rank];
    let mut right_strides = vec![0usize; rank];
    let mut cur_left_stride = 1usize;
    let mut cur_right_stride = 1usize;
    for d in (0..rank).rev() {
        let l_dim = left_shape.len().checked_sub(rank - d).map(|i| left_shape[i]).unwrap_or(1);
        let r_dim = right_shape.len().checked_sub(rank - d).map(|i| right_shape[i]).unwrap_or(1);
        if l_dim > 1 {
            left_strides[d] = cur_left_stride;
            cur_left_stride *= l_dim;
        }
        if r_dim > 1 {
            right_strides[d] = cur_right_stride;
            cur_right_stride *= r_dim;
        }
    }

    let mut output = Vec::with_capacity(output_len);
    let mut coords = vec![0usize; rank];
    let mut left_idx = 0usize;
    let mut right_idx = 0usize;

    for _ in 0..output_len {
        output.push(left[left_idx] + right[right_idx]);
        for d in (0..rank).rev() {
            coords[d] += 1;
            left_idx += left_strides[d];
            right_idx += right_strides[d];
            if coords[d] < output_shape[d] {
                break;
            }
            left_idx -= coords[d] * left_strides[d];
            right_idx -= coords[d] * right_strides[d];
            coords[d] = 0;
        }
    }
    output
}

#[inline]
fn g0_ir_add_in_place(
    mut left: Vec<f32>,
    right: &[f32],
    right_shape: &[usize],
    output_shape: &[usize],
) -> Vec<f32> {
    if left.len() == right.len() {
        for (output, &value) in left.iter_mut().zip(right.iter()) {
            *output += value;
        }
        return left;
    }
    if right_shape.len() == 1 && output_shape.last().copied() == Some(right.len()) {
        for row in left.chunks_exact_mut(right.len()) {
            for (output, &value) in row.iter_mut().zip(right.iter()) {
                *output += value;
            }
        }
        return left;
    }

    let rank = output_shape.len();
    let mut right_strides = vec![0usize; rank];
    let mut right_stride = 1usize;
    for dimension in (0..rank).rev() {
        let right_dimension = right_shape
            .len()
            .checked_sub(rank - dimension)
            .map(|index| right_shape[index])
            .unwrap_or(1);
        if right_dimension > 1 {
            right_strides[dimension] = right_stride;
            right_stride *= right_dimension;
        }
    }

    let mut coordinates = vec![0usize; rank];
    let mut right_index = 0usize;
    for output in &mut left {
        *output += right[right_index];
        for dimension in (0..rank).rev() {
            coordinates[dimension] += 1;
            right_index += right_strides[dimension];
            if coordinates[dimension] < output_shape[dimension] {
                break;
            }
            right_index -= coordinates[dimension] * right_strides[dimension];
            coordinates[dimension] = 0;
        }
    }
    left
}

#[inline]
fn g0_ir_softmax_last_axis(input: &[f32], width: usize) -> Vec<f32> {
    let mut output = input.to_vec();
    g0_ir_softmax_last_axis_in_place(&mut output, width);
    output
}

#[inline]
fn g0_ir_softmax_last_axis_in_place(input: &mut [f32], width: usize) {
    for row in input.chunks_exact_mut(width) {
        let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for value in row.iter_mut() {
            *value = g0_ir_exp(*value - max_val);
        }
        let sum: f32 = row.iter().sum();
        let inv_sum = 1.0f32 / sum;
        for value in row {
            *value *= inv_sum;
        }
    }
}

/// Softmax over rows of `width`; a row whose elements all equal `mask_value`
/// becomes zeros.
#[inline]
fn g0_ir_masked_softmax_last_axis_in_place(input: &mut [f32], width: usize, mask_value: f32) {
    for row in input.chunks_exact_mut(width) {
        if row.iter().all(|&value| value == mask_value) {
            row.fill(0.0);
            continue;
        }
        let max_val = row.iter().copied().fold(f32::NEG_INFINITY, f32::max);
        for value in row.iter_mut() {
            *value = g0_ir_exp(*value - max_val);
        }
        let sum: f32 = row.iter().sum();
        let inv_sum = 1.0f32 / sum;
        for value in row {
            *value *= inv_sum;
        }
    }
}

/// `e^value` in f32, branch-free so loops over it vectorize (Cephes `expf`
/// polynomial, within about 2 ulp of the libm result). Inputs below
/// `ln(f32::MIN_POSITIVE)` give zero.
#[inline(always)]
fn g0_ir_exp(value: f32) -> f32 {
    const LN2_HI: f32 = 0.693_359_4;
    const LN2_LO: f32 = -2.121_944_4e-4;
    // A comparison rather than `min`, so NaN propagates; e^89 overflows.
    let clamped = if value > 89.0 { 89.0 } else { value };
    // clamped = n ln2 + r with |r| <= ln2 / 2, then e^clamped = 2^n e^r. The
    // scale 2^n is built from exponent bits, which reach only 2^127.
    let n = (clamped * std::f32::consts::LOG2_E).round();
    let r = clamped - n * LN2_HI - n * LN2_LO;
    let mut series = 1.987_569_1e-4;
    for coefficient in [1.398_199_9e-3, 8.333_452e-3, 4.166_579_6e-2, 0.166_666_65, 0.5] {
        series = series * r + coefficient;
    }
    let exponent = (n as i32).min(127);
    let scale = f32::from_bits((exponent.wrapping_add(127) as u32) << 23);
    let exp = (series * r * r + r + 1.0) * scale * if n > 127.0 { 2.0 } else { 1.0 };
    if value < -87.3 {
        0.0
    } else {
        exp
    }
}

#[allow(dead_code)]
#[inline]
fn g0_ir_transpose(input: &[f32], input_shape: &[usize], perm: &[usize]) -> Vec<f32> {
    let rank = input_shape.len();
    if rank == 0 {
        return input.to_vec();
    }
    let mut input_strides = vec![1; rank];
    for i in (0..rank - 1).rev() {
        input_strides[i] = input_strides[i + 1] * input_shape[i + 1];
    }
    let output_shape: Vec<usize> = perm.iter().map(|&axis| input_shape[axis]).collect();
    let strides: Vec<usize> = perm.iter().map(|&axis| input_strides[axis]).collect();
    let output_len: usize = output_shape.iter().product();
    let mut output = Vec::with_capacity(output_len);
    if output_len == 0 {
        return output;
    }

    // Odometer over the outer output axes; the last output axis is one run,
    // copied directly when it is contiguous in the input.
    let (inner, inner_stride) = (output_shape[rank - 1], strides[rank - 1]);
    let mut coordinates = vec![0usize; rank - 1];
    let mut base = 0usize;
    loop {
        if inner_stride == 1 {
            output.extend_from_slice(&input[base..base + inner]);
        } else {
            output.extend((0..inner).map(|position| input[base + position * inner_stride]));
        }
        let mut axis = rank - 1;
        loop {
            if axis == 0 {
                return output;
            }
            axis -= 1;
            coordinates[axis] += 1;
            if coordinates[axis] < output_shape[axis] {
                base += strides[axis];
                break;
            }
            base -= (output_shape[axis] - 1) * strides[axis];
            coordinates[axis] = 0;
        }
    }
}
