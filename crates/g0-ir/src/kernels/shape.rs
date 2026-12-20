#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn transpose<T: Copy>(
    input: &[T],
    input_shape: &[usize],
    perm: &[usize],
    output_shape: &[usize],
) -> Vec<T> {
    let input_strides = row_major_strides(input_shape);
    let permuted_strides = perm
        .iter()
        .map(|axis| input_strides[*axis])
        .collect::<Vec<_>>();
    copy_strided(input, 0, output_shape, &permuted_strides)
}

#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn concat<T: Copy>(inputs: &[(&[T], &[usize])], axis: usize, output_shape: &[usize]) -> Vec<T> {
    let outer = element_count(&output_shape[..axis]);
    let inner = element_count(&output_shape[axis + 1..]);
    let mut output = Vec::with_capacity(element_count(output_shape));
    for outer_index in 0..outer {
        for (data, shape) in inputs {
            let chunk = shape[axis] * inner;
            output.extend_from_slice(&data[outer_index * chunk..(outer_index + 1) * chunk]);
        }
    }
    output
}

/// Gathers slices along `axis`. Returns `None` if an index is out of range.
/// Negative indices count from the end of the axis.
#[cfg_attr(g0_ir_benchmark, inline(never))]
// links: DES-NUM-005
// satisfies: REQ-NUM-013
pub fn gather<T: Copy>(
    data: &[T],
    data_shape: &[usize],
    indices: &[i64],
    axis: usize,
) -> Option<Vec<T>> {
    let outer = element_count(&data_shape[..axis]);
    let inner = element_count(&data_shape[axis + 1..]);
    let dim = data_shape[axis] as i64;
    let mut output = Vec::with_capacity(outer * indices.len() * inner);
    for outer_index in 0..outer {
        for index in indices {
            let index = if *index < 0 { *index + dim } else { *index };
            if index < 0 || index >= dim {
                return None;
            }
            let start = (outer_index * data_shape[axis] + index as usize) * inner;
            output.extend_from_slice(&data[start..start + inner]);
        }
    }
    Some(output)
}

/// Per-axis `(start, step)` pairs after clamping; axes without a slice use
/// `(0, 1)`. Uses the same clamping rules as the structural validator.
#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn slice_plan(
    input_shape: &[usize],
    starts: &[i64],
    axes: &[usize],
    steps: &[i64],
) -> Vec<(i64, i64)> {
    let mut plan = vec![(0i64, 1i64); input_shape.len()];
    for ((start, axis), step) in starts.iter().zip(axes).zip(steps) {
        let dim = input_shape[*axis] as i64;
        let start = if *start < 0 { *start + dim } else { *start };
        let start = if *step > 0 {
            start.clamp(0, dim)
        } else {
            start.clamp(-1, dim - 1)
        };
        plan[*axis] = (start, *step);
    }
    plan
}

#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn slice<T: Copy>(
    input: &[T],
    input_shape: &[usize],
    plan: &[(i64, i64)],
    output_shape: &[usize],
) -> Vec<T> {
    let input_strides = row_major_strides(input_shape);
    if plan.iter().all(|&(_, step)| step > 0) {
        // Positive steps: a strided view starting at the first selected element.
        let offset = plan
            .iter()
            .zip(&input_strides)
            .map(|(&(start, _), stride)| start as usize * stride)
            .sum::<usize>();
        let strides = plan
            .iter()
            .zip(&input_strides)
            .map(|(&(_, step), stride)| step as usize * stride)
            .collect::<Vec<_>>();
        return copy_strided(input, offset, output_shape, &strides);
    }
    (0..element_count(output_shape))
        .map(|flat_index| {
            let mut remainder = flat_index;
            let mut input_index = 0i64;
            for axis in (0..output_shape.len()).rev() {
                let coordinate = (remainder % output_shape[axis]) as i64;
                remainder /= output_shape[axis];
                let (start, step) = plan[axis];
                input_index += (start + coordinate * step) * input_strides[axis] as i64;
            }
            input[input_index as usize]
        })
        .collect()
}

/// Constant-mode padding. `pads` holds all "before" amounts followed by all
/// "after" amounts.
pub fn pad<T: Copy>(
    input: &[T],
    input_shape: &[usize],
    pads: &[usize],
    value: T,
    output_shape: &[usize],
) -> Vec<T> {
    let input_strides = row_major_strides(input_shape);
    (0..element_count(output_shape))
        .map(|flat_index| {
            let mut remainder = flat_index;
            let mut input_index = 0;
            for axis in (0..output_shape.len()).rev() {
                let coordinate = remainder % output_shape[axis];
                remainder /= output_shape[axis];
                if coordinate < pads[axis] || coordinate - pads[axis] >= input_shape[axis] {
                    return value;
                }
                input_index += (coordinate - pads[axis]) * input_strides[axis];
            }
            input[input_index]
        })
        .collect()
}

/// Selects `on_true` where `condition` holds and `on_false` otherwise.
#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn where_select<T: Copy>(
    condition: &[bool],
    condition_shape: &[usize],
    on_true: &[T],
    true_shape: &[usize],
    on_false: &[T],
    false_shape: &[usize],
    output_shape: &[usize],
) -> Vec<T> {
    let rank = output_shape.len();
    let condition_strides = aligned_strides(condition_shape, rank);
    let true_strides = aligned_strides(true_shape, rank);
    let false_strides = aligned_strides(false_shape, rank);
    let mut output = Vec::with_capacity(element_count(output_shape));
    walk_strided(
        output_shape,
        [&condition_strides, &true_strides, &false_strides],
        |[c, t, f]| {
            output.push(if condition[c] {
                on_true[t]
            } else {
                on_false[f]
            })
        },
    );
    output
}

