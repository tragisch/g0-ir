/// NCHW / OIHW convolution via im2col or a grouped and dilated loop.
/// `pads` is `[top, left, bottom, right]`.
#[allow(clippy::too_many_arguments)]
#[cfg_attr(g0_ir_benchmark, inline(never))]
pub fn conv2d<F: Float>(
    input: &[F],
    input_shape: &[usize],
    weights: &[F],
    weights_shape: &[usize],
    bias: Option<&[F]>,
    strides: [usize; 2],
    pads: [usize; 4],
    dilations: [usize; 2],
    groups: usize,
    output_shape: &[usize],
) -> Vec<F> {
    // Fast path: single group, no dilation — im2col + matmul.
    if groups == 1 && dilations == [1, 1] {
        return conv2d_im2col(
            input,
            input_shape,
            weights,
            weights_shape,
            bias,
            strides,
            pads,
            output_shape,
            std::thread::available_parallelism()
                .map(|n| n.get())
                .unwrap_or(1),
        );
    }
    conv2d_naive(
        input,
        input_shape,
        weights,
        weights_shape,
        bias,
        strides,
        pads,
        dilations,
        groups,
        output_shape,
    )
}

#[allow(clippy::too_many_arguments)]
// links: DES-NUM-006
// links: DES-NUM-007
// satisfies: REQ-NUM-017
// satisfies: REQ-NUM-018
// satisfies: REQ-NUM-019
pub(crate) fn conv2d_im2col<F: Float>(
    input: &[F],
    input_shape: &[usize],
    weights: &[F],
    weights_shape: &[usize],
    bias: Option<&[F]>,
    strides: [usize; 2],
    pads: [usize; 4],
    output_shape: &[usize],
    threads: usize,
) -> Vec<F> {
    let (batch, in_channels, in_height, in_width) = (
        input_shape[0],
        input_shape[1],
        input_shape[2],
        input_shape[3],
    );
    let (out_channels, _, kernel_height, kernel_width) = (
        weights_shape[0],
        weights_shape[1],
        weights_shape[2],
        weights_shape[3],
    );
    let (out_height, out_width) = (output_shape[2], output_shape[3]);
    let patch = in_channels * kernel_height * kernel_width;
    let out_positions = out_height * out_width;

    // im2col: [patch, out_positions] per batch element
    let mut col = vec![F::ZERO; batch * patch * out_positions];
    for n in 0..batch {
        let col_n = &mut col[n * patch * out_positions..][..patch * out_positions];
        for oy in 0..out_height {
            for ox in 0..out_width {
                let pos = oy * out_width + ox;
                for c in 0..in_channels {
                    let in_plane = (n * in_channels + c) * in_height * in_width;
                    for ky in 0..kernel_height {
                        let y = oy * strides[0] + ky;
                        let yi = y as isize - pads[0] as isize;
                        for kx in 0..kernel_width {
                            let x = ox * strides[1] + kx;
                            let xi = x as isize - pads[1] as isize;
                            let value = if yi >= 0
                                && yi < in_height as isize
                                && xi >= 0
                                && xi < in_width as isize
                            {
                                input[in_plane + yi as usize * in_width + xi as usize]
                            } else {
                                F::ZERO
                            };
                            col_n[(c * kernel_height * kernel_width + ky * kernel_width + kx)
                                * out_positions
                                + pos] = value;
                        }
                    }
                }
            }
        }
    }

    // weights: [out_channels, patch] x col: [patch, out_positions] -> [out_channels, out_positions]
    // The output starts at the bias and matmul_2d accumulates onto it in
    // patch order (channel, ky, kx): the same summation order as
    // conv2d_naive, so both paths round identically.
    let mut output = vec![F::ZERO; batch * out_channels * out_positions];
    if output.is_empty() {
        return output;
    }
    if let Some(bias) = bias {
        for (index, plane) in output.chunks_exact_mut(out_positions).enumerate() {
            plane.fill(bias[index % out_channels]);
        }
    }
    // A single large image has no batch parallelism. Each worker owns
    // complete output channels and keeps the original reduction order.
    if batch == 1
        && threads > 1
        && out_channels >= 16
        && output.len().saturating_mul(patch) >= 1 << 22
    {
        let rows = out_channels
            .div_ceil(threads.min(4))
            .next_multiple_of(MATMUL_ROWS);
        std::thread::scope(|scope| {
            let mut chunks = output.chunks_mut(rows * out_positions).enumerate();
            let compute = |(i, dst): (usize, &mut [F])| {
                matmul_2d(
                    &weights[i * rows * patch..],
                    dst.len() / out_positions,
                    patch,
                    &col,
                    out_positions,
                    dst,
                );
            };
            let first = chunks.next().unwrap();
            for chunk in chunks {
                scope.spawn(move || compute(chunk));
            }
            compute(first);
        });
    } else {
        let image_size = out_channels * out_positions;
        let compute = |(index, dst): (usize, &mut [F])| {
            let start = index * patch * out_positions;
            matmul_2d(
                weights,
                out_channels,
                patch,
                &col[start..],
                out_positions,
                dst,
            );
        };
        if threads > 1 && batch >= threads {
            let chunk = batch.div_ceil(threads);
            std::thread::scope(|scope| {
                for (i, images) in output.chunks_mut(chunk * image_size).enumerate() {
                    scope.spawn(move || {
                        for (j, dst) in images.chunks_mut(image_size).enumerate() {
                            compute((i * chunk + j, dst));
                        }
                    });
                }
            });
        } else {
            output.chunks_mut(image_size).enumerate().for_each(compute);
        }
    }
    output
}

