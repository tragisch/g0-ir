pub fn element_count(shape: &[usize]) -> usize {
    shape.iter().product()
}

pub fn row_major_strides(shape: &[usize]) -> Vec<usize> {
    let mut strides = vec![1; shape.len()];
    for axis in (0..shape.len().saturating_sub(1)).rev() {
        strides[axis] = strides[axis + 1] * shape[axis + 1];
    }
    strides
}

/// Strides of `shape` aligned to the trailing dimensions of a rank-`rank`
/// broadcast shape. Broadcast (size-one or missing) dimensions get stride 0.
fn aligned_strides(shape: &[usize], rank: usize) -> Vec<usize> {
    let mut strides = vec![0; rank];
    let offset = rank - shape.len();
    let mut stride = 1;
    for axis in (0..shape.len()).rev() {
        strides[offset + axis] = if shape[axis] != 1 { stride } else { 0 };
        stride *= shape[axis];
    }
    strides
}

fn broadcast_index(flat_index: usize, output_shape: &[usize], strides: &[usize]) -> usize {
    let mut remainder = flat_index;
    let mut index = 0;
    for axis in (0..output_shape.len()).rev() {
        let coordinate = remainder % output_shape[axis];
        remainder /= output_shape[axis];
        index += coordinate * strides[axis];
    }
    index
}

/// Visits every element of `shape` in row-major order and passes `visit` the
/// matching flat offset into each of `N` operands, given each operand's
/// per-axis `strides` (aligned to `shape`, zero for broadcast axes).
///
/// Axes that every operand walks contiguously are merged and size-one axes
/// dropped first, so the innermost loop is as long as possible and needs no
/// division; same-shape and scalar operands become a single loop.
fn walk_strided<const N: usize>(
    shape: &[usize],
    strides: [&[usize]; N],
    mut visit: impl FnMut([usize; N]),
) {
    walk_strided_runs(shape, strides, |base, inner, inner_strides| {
        for position in 0..inner {
            visit(std::array::from_fn(|operand| {
                base[operand] + position * inner_strides[operand]
            }));
        }
    });
}

/// Copies the strided view of `input` with the given `shape` and per-axis
/// `strides`, starting at `offset`, into a new row-major vector. Runs that
/// are contiguous in `input` are copied as whole slices.
fn copy_strided<T: Copy>(
    input: &[T],
    offset: usize,
    shape: &[usize],
    strides: &[usize],
) -> Vec<T> {
    let mut output = Vec::with_capacity(element_count(shape));
    walk_strided_runs(shape, [strides], |[base], inner, [stride]| {
        let start = offset + base;
        if stride == 1 {
            output.extend_from_slice(&input[start..start + inner]);
        } else {
            output.extend((0..inner).map(|position| input[start + position * stride]));
        }
    });
    output
}

/// The loop behind [`walk_strided`]: calls `run` with the operand offsets
/// at the start of each innermost run, the run length, and the operands'
/// strides along it.
fn walk_strided_runs<const N: usize>(
    shape: &[usize],
    strides: [&[usize]; N],
    mut run: impl FnMut([usize; N], usize, [usize; N]),
) {
    if shape.contains(&0) {
        return;
    }
    let mut dims: Vec<(usize, [usize; N])> = Vec::with_capacity(shape.len());
    for (axis, &dim) in shape.iter().enumerate() {
        if dim == 1 {
            continue;
        }
        let axis_strides: [usize; N] = std::array::from_fn(|operand| strides[operand][axis]);
        match dims.last_mut() {
            Some((outer, outer_strides))
                if (0..N).all(|operand| outer_strides[operand] == axis_strides[operand] * dim) =>
            {
                *outer *= dim;
                *outer_strides = axis_strides;
            }
            _ => dims.push((dim, axis_strides)),
        }
    }
    let (inner, inner_strides) = dims.last().copied().unwrap_or((1, [0; N]));
    let outer = &dims[..dims.len().saturating_sub(1)];
    let mut coordinates = vec![0usize; outer.len()];
    let mut base = [0usize; N];
    loop {
        run(base, inner, inner_strides);
        let mut axis = outer.len();
        loop {
            if axis == 0 {
                return;
            }
            axis -= 1;
            let (dim, axis_strides) = outer[axis];
            coordinates[axis] += 1;
            if coordinates[axis] < dim {
                for operand in 0..N {
                    base[operand] += axis_strides[operand];
                }
                break;
            }
            for operand in 0..N {
                base[operand] -= (dim - 1) * axis_strides[operand];
            }
            coordinates[axis] = 0;
        }
    }
}

