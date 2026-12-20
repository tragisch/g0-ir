/// Aggregation applied to the selected tensor axes.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
#[non_exhaustive]
pub enum Reduction {
    Sum,
    Mean,
    Max,
    Min,
}

/// Reduces over sorted, unique `axes`. Returns `None` for a mean, max, or
/// min over an empty dimension.
#[cfg_attr(g0_ir_benchmark, inline(never))]
// links: DES-NUM-005
// satisfies: REQ-NUM-011
// satisfies: REQ-NUM-012
pub fn reduce<F: Float>(
    input: &[F],
    input_shape: &[usize],
    axes: &[usize],
    keepdims: bool,
    reduction: Reduction,
) -> Option<Vec<F>> {
    let kept_shape = input_shape
        .iter()
        .enumerate()
        .map(|(axis, dim)| if axes.contains(&axis) { 1 } else { *dim })
        .collect::<Vec<_>>();
    // Keeping reduced dimensions as size one does not change the flat layout,
    // so `keepdims` only affects the reported shape.
    let _ = keepdims;
    let output_len = element_count(&kept_shape);
    let output_strides = row_major_strides(&kept_shape);
    let mut output = match reduction {
        Reduction::Sum | Reduction::Mean => vec![F::ZERO; output_len],
        Reduction::Max => vec![F::NEG_INFINITY; output_len],
        Reduction::Min => vec![F::INFINITY; output_len],
    };
    let mut counts = vec![0usize; output_len];
    let input_strides = row_major_strides(input_shape);
    let reduced_strides = output_strides
        .iter()
        .enumerate()
        .map(|(axis, stride)| if axes.contains(&axis) { 0 } else { *stride })
        .collect::<Vec<_>>();

    walk_strided(
        input_shape,
        [&input_strides, &reduced_strides],
        |[input_index, output_index]| {
            let value = input[input_index];
            match reduction {
                Reduction::Sum | Reduction::Mean => output[output_index] += value,
                Reduction::Max => output[output_index] = output[output_index].max(value),
                Reduction::Min => output[output_index] = output[output_index].min(value),
            }
            counts[output_index] += 1;
        },
    );

    match reduction {
        Reduction::Sum => {}
        Reduction::Mean => {
            for (value, count) in output.iter_mut().zip(counts.iter().copied()) {
                if count == 0 {
                    return None;
                }
                *value /= F::from_usize(count);
            }
        }
        Reduction::Max | Reduction::Min => {
            if counts.contains(&0) {
                return None;
            }
        }
    }
    Some(output)
}

/// Numerically stable softmax along `axis`.
#[cfg_attr(g0_ir_benchmark, inline(never))]
// links: DES-NUM-008
// satisfies: REQ-NUM-021
pub fn softmax<F: Float>(input: &[F], shape: &[usize], axis: usize) -> Vec<F> {
    let width = shape[axis];
    let inner = element_count(&shape[axis + 1..]);
    let outer = element_count(&shape[..axis]);
    let mut output = vec![F::ZERO; input.len()];
    if width == 0 {
        return output;
    }
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let base = outer_index * width * inner + inner_index;
            let max_value = (0..width)
                .map(|position| input[base + position * inner])
                .fold(F::NEG_INFINITY, F::max);
            let mut sum = F::ZERO;
            for position in 0..width {
                let exp = (input[base + position * inner] - max_value).exp();
                output[base + position * inner] = exp;
                sum += exp;
            }
            for position in 0..width {
                output[base + position * inner] /= sum;
            }
        }
    }
    output
}

/// [`softmax`] that writes zeros for lanes whose elements all equal
/// `mask_value`, like `Where(all_equal, 0, softmax(x))`.
#[cfg_attr(g0_ir_benchmark, inline(never))]
// links: DES-NUM-008
// satisfies: REQ-NUM-021
pub fn masked_softmax<F: Float>(
    input: &[F],
    shape: &[usize],
    axis: usize,
    mask_value: F,
) -> Vec<F> {
    let width = shape[axis];
    let inner = element_count(&shape[axis + 1..]);
    let mut output = softmax(input, shape, axis);
    if width == 0 {
        return output;
    }
    let outer = element_count(&shape[..axis]);
    for outer_index in 0..outer {
        for inner_index in 0..inner {
            let base = outer_index * width * inner + inner_index;
            if (0..width).all(|position| input[base + position * inner] == mask_value) {
                for position in 0..width {
                    output[base + position * inner] = F::ZERO;
                }
            }
        }
    }
    output
}

