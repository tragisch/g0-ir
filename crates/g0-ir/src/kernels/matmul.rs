/// Matrix multiplication for rank-2 and batched rank-2+ operands. Leading
/// batch dimensions broadcast; the final two dimensions are contracted.
#[cfg_attr(g0_ir_benchmark, inline(never))]
// links: DES-NUM-006
// satisfies: REQ-NUM-015
// satisfies: REQ-NUM-020
pub fn matmul<F: Float>(
    left: &[F],
    left_shape: &[usize],
    right: &[F],
    right_shape: &[usize],
    output_shape: &[usize],
) -> Vec<F> {
    let left_rank = left_shape.len();
    let right_rank = right_shape.len();
    let (m, k) = (left_shape[left_rank - 2], left_shape[left_rank - 1]);
    let n = right_shape[right_rank - 1];
    let batch_shape = &output_shape[..output_shape.len() - 2];
    let batch_rank = batch_shape.len();
    let left_batch_strides = aligned_strides(&left_shape[..left_rank - 2], batch_rank);
    let right_batch_strides = aligned_strides(&right_shape[..right_rank - 2], batch_rank);
    let batches = element_count(batch_shape);
    let mut output = vec![F::ZERO; batches * m * n];

    for batch in 0..batches {
        let left_offset = broadcast_index(batch, batch_shape, &left_batch_strides) * m * k;
        let right_offset = broadcast_index(batch, batch_shape, &right_batch_strides) * k * n;
        let output_offset = batch * m * n;
        matmul_2d(
            &left[left_offset..],
            m,
            k,
            &right[right_offset..],
            n,
            &mut output[output_offset..][..m * n],
        );
    }
    output
}
