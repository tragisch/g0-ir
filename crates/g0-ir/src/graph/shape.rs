use super::AttributeValue;

/// Number of elements of `Range(start, limit, delta)`, or `None` for an
/// invalid delta.
pub(crate) fn range_length(start: f64, limit: f64, delta: f64) -> Option<usize> {
    if !start.is_finite() || !limit.is_finite() || !delta.is_finite() || delta == 0.0 {
        return None;
    }
    let length = ((limit - start) / delta).ceil().max(0.0);
    if !length.is_finite() || length >= isize::MAX as f64 {
        return None;
    }
    Some(length as usize)
}

pub(crate) fn range_integer(value: &AttributeValue) -> Option<i64> {
    match value {
        AttributeValue::Int(value) => Some(*value),
        AttributeValue::Float(value)
            if value.fract() == 0. && *value >= i64::MIN as f64 && *value < -(i64::MIN as f64) =>
        {
            Some(*value as i64)
        }
        _ => None,
    }
}

pub(crate) fn range_length_i64(start: i64, limit: i64, delta: i64) -> Option<usize> {
    if delta == 0 {
        return None;
    }
    let distance = (limit as i128 - start as i128) * i128::from(delta.signum());
    let step = i128::from(delta).abs();
    let length = if distance <= 0 {
        0
    } else {
        (distance + step - 1) / step
    };
    usize::try_from(length)
        .ok()
        .filter(|&n| n <= isize::MAX as usize)
}

pub(crate) fn broadcast_shape(left: &[usize], right: &[usize]) -> Option<Vec<usize>> {
    let rank = left.len().max(right.len());
    let mut output = Vec::with_capacity(rank);

    for index in 0..rank {
        let left_dim = dim_from_end(left, index).unwrap_or(1);
        let right_dim = dim_from_end(right, index).unwrap_or(1);
        let dim = match (left_dim, right_dim) {
            (a, b) if a == b => a,
            (1, b) => b,
            (a, 1) => a,
            _ => return None,
        };
        output.push(dim);
    }

    output.reverse();
    Some(output)
}

pub(crate) fn checked_element_count(shape: &[usize]) -> Option<usize> {
    // Even an empty tensor needs representable strides for its nonzero axes.
    let nonzero = shape
        .iter()
        .try_fold(1usize, |count, &dim| count.checked_mul(dim.max(1)))?;
    if nonzero > isize::MAX as usize {
        return None;
    }
    Some(if shape.contains(&0) { 0 } else { nonzero })
}

pub(crate) fn element_count(shape: &[usize]) -> usize {
    checked_element_count(shape).expect("validated tensor shape")
}

fn dim_from_end(shape: &[usize], index: usize) -> Option<usize> {
    shape
        .len()
        .checked_sub(index + 1)
        .map(|offset| shape[offset])
}

pub(super) fn normalize_axis(axis: i64, rank: usize) -> Option<usize> {
    let normalized = if axis < 0 { rank as i64 + axis } else { axis };
    (normalized >= 0 && normalized < rank as i64).then_some(normalized as usize)
}

pub(super) fn normalize_axes(axes: &[i64], rank: usize) -> Option<Vec<usize>> {
    if axes.is_empty() {
        return None;
    }
    let mut normalized = axes
        .iter()
        .map(|axis| normalize_axis(*axis, rank))
        .collect::<Option<Vec<_>>>()?;
    normalized.sort_unstable();
    normalized.dedup();
    (normalized.len() == axes.len()).then_some(normalized)
}

pub(super) fn reduced_shape(shape: &[usize], axes: &[usize], keepdims: bool) -> Vec<usize> {
    if keepdims {
        shape
            .iter()
            .enumerate()
            .map(|(index, dim)| if axes.contains(&index) { 1 } else { *dim })
            .collect()
    } else {
        shape
            .iter()
            .enumerate()
            .filter_map(|(index, dim)| (!axes.contains(&index)).then_some(*dim))
            .collect()
    }
}

// links: DES-OPS-005
// satisfies: REQ-OPS-061
pub(crate) fn slice_length(dimension: usize, start: i64, end: i64, step: i64) -> usize {
    let dimension = dimension as i64;
    if step > 0 {
        let start = (if start < 0 { start + dimension } else { start }).clamp(0, dimension);
        let end = (if end < 0 { end + dimension } else { end }).clamp(0, dimension);
        if end <= start {
            0
        } else {
            ((end - start - 1) / step + 1) as usize
        }
    } else {
        let start = (if start < 0 { start + dimension } else { start })
            .clamp(-1, dimension.saturating_sub(1));
        let end =
            (if end < 0 { end + dimension } else { end }).clamp(-1, dimension.saturating_sub(1));
        if start <= end {
            0
        } else {
            ((start - end - 1) as u64 / step.unsigned_abs() + 1) as usize
        }
    }
}

// links: DES-OPS-007
// satisfies: REQ-OPS-059
pub(crate) fn convolution_output_dim(
    input: usize,
    kernel: usize,
    pad_before: usize,
    pad_after: usize,
    stride: usize,
    dilation: usize,
) -> Option<usize> {
    let effective_kernel = dilation
        .checked_mul(kernel.checked_sub(1)?)?
        .checked_add(1)?;
    let padded_input = input.checked_add(pad_before)?.checked_add(pad_after)?;
    Some(padded_input.checked_sub(effective_kernel)? / stride + 1)
}
