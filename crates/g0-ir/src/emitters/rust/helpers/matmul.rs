#[inline]
// links: DES-NUM-006
// satisfies: REQ-NUM-015
fn g0_ir_matmul(left: &[f32], right: &[f32], m: usize, k: usize, n: usize) -> Vec<f32> {
    let num_threads = if m < 64 {
        1
    } else {
        std::thread::available_parallelism()
            .map(|n| n.get())
            .unwrap_or(1)
            .min(m / 32)
    };

    g0_ir_matmul_with_threads(left, right, m, k, n, num_threads)
}

fn g0_ir_matmul_with_threads(
    left: &[f32],
    right: &[f32],
    m: usize,
    k: usize,
    n: usize,
    num_threads: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; m * n];
    if num_threads <= 1 {
        g0_ir_kernels::matmul_2d(left, m, k, right, n, &mut output);
    } else {
        let chunk_size = m.div_ceil(num_threads);
        std::thread::scope(|s| {
            for (chunk_idx, out_chunk) in output.chunks_mut(chunk_size * n).enumerate() {
                let row_start = chunk_idx * chunk_size;
                let chunk_rows = out_chunk.len() / n;
                let left_chunk = &left[row_start * k..(row_start + chunk_rows) * k];
                s.spawn(move || {
                    g0_ir_kernels::matmul_2d(left_chunk, chunk_rows, k, right, n, out_chunk)
                });
            }
        });
    }
    output
}

/// The emitter stores each k-by-32 panel contiguously.
#[inline]
// links: DES-NUM-007
// satisfies: REQ-NUM-016
fn g0_ir_matrix_vector(left: &[f32], packed: &[f32], k: usize, n: usize) -> Vec<f32> {
    let mut output = vec![0.0; n];
    for (dst, panel) in output.chunks_exact_mut(32).zip(packed.chunks_exact(k * 32)) {
        g0_ir_kernels::matmul_2d(left, 1, k, panel, 32, dst);
    }
    output
}

/// `batches` products of `m×k` and `k×n` matrices. A batch stride of zero
/// reuses one operand for every batch.
#[inline]
#[allow(clippy::too_many_arguments)]
// links: DES-NUM-006
// satisfies: REQ-NUM-015
fn g0_ir_batched_matmul(
    left: &[f32],
    right: &[f32],
    batches: usize,
    left_stride: usize,
    right_stride: usize,
    m: usize,
    k: usize,
    n: usize,
) -> Vec<f32> {
    let mut output = vec![0.0f32; batches * m * n];
    for (batch, out) in output.chunks_exact_mut(m * n).enumerate() {
        let left = &left[batch * left_stride..][..m * k];
        let right = &right[batch * right_stride..][..k * n];
        g0_ir_kernels::matmul_2d(left, m, k, right, n, out);
    }
    output
}
