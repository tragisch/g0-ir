/// Inference-mode batch normalization over NCHW channels.
// links: DES-NUM-008
// satisfies: REQ-NUM-022
pub fn batch_norm2d<F: Float>(
    input: &[F],
    input_shape: &[usize],
    scale: &[F],
    bias: &[F],
    mean: &[F],
    variance: &[F],
    epsilon: F,
) -> Vec<F> {
    let channels = input_shape[1];
    let plane = input_shape[2] * input_shape[3];
    input
        .iter()
        .enumerate()
        .map(|(index, value)| {
            let channel = (index / plane) % channels;
            (*value - mean[channel]) / (variance[channel] + epsilon).sqrt() * scale[channel]
                + bias[channel]
        })
        .collect()
}

/// Layer normalization over trailing groups of `group_size` elements.
#[cfg_attr(g0_ir_benchmark, inline(never))]
// links: DES-NUM-008
// satisfies: REQ-NUM-022
pub fn layer_norm<F: Float>(
    input: &[F],
    group_size: usize,
    scale: Option<&[F]>,
    bias: Option<&[F]>,
    epsilon: F,
) -> Vec<F> {
    let mut output = vec![F::ZERO; input.len()];
    if group_size == 0 {
        return output;
    }
    for (group, out) in input
        .chunks_exact(group_size)
        .zip(output.chunks_exact_mut(group_size))
    {
        let mean = lane_sum(group, |value| value) / F::from_usize(group_size);
        let variance =
            lane_sum(group, |value| (value - mean) * (value - mean)) / F::from_usize(group_size);
        let inverse = F::ONE / (variance + epsilon).sqrt();
        for (out, value) in out.iter_mut().zip(group) {
            *out = (*value - mean) * inverse;
        }
        if let Some(scale) = scale {
            for (out, scale) in out.iter_mut().zip(scale) {
                *out *= *scale;
            }
        }
        if let Some(bias) = bias {
            for (out, bias) in out.iter_mut().zip(bias) {
                *out += *bias;
            }
        }
    }
    output
}

/// Sums `map(value)` over `values` into eight interleaved partial sums
/// (element `i` goes to lane `i % 8`), combined pairwise at the end. The order
/// is fixed, so results are deterministic, and the independent lanes let the
/// loop vectorize.
#[inline]
fn lane_sum<F: Float>(values: &[F], map: impl Fn(F) -> F) -> F {
    let mut lanes = [F::ZERO; 8];
    let chunks = values.chunks_exact(8);
    let remainder = chunks.remainder();
    for chunk in chunks {
        for (lane, value) in lanes.iter_mut().zip(chunk) {
            *lane += map(*value);
        }
    }
    for (lane, value) in lanes.iter_mut().zip(remainder) {
        *lane += map(*value);
    }
    ((lanes[0] + lanes[4]) + (lanes[2] + lanes[6]))
        + ((lanes[1] + lanes[5]) + (lanes[3] + lanes[7]))
}

/// Root-mean-square normalization over trailing groups of `group_size` elements.
// links: DES-NUM-008
// satisfies: REQ-NUM-022
pub fn rms_norm<F: Float>(
    input: &[F],
    group_size: usize,
    scale: Option<&[F]>,
    epsilon: F,
) -> Vec<F> {
    let mut output = Vec::with_capacity(input.len());
    if group_size == 0 {
        return output;
    }
    for group in input.chunks_exact(group_size) {
        let mean_square =
            group.iter().map(|value| *value * *value).sum::<F>() / F::from_usize(group_size);
        let inverse = F::ONE / (mean_square + epsilon).sqrt();
        for (index, value) in group.iter().enumerate() {
            let normalized = *value * inverse;
            output.push(match scale {
                Some(scale) => normalized * scale[index],
                None => normalized,
            });
        }
    }
    output
}

