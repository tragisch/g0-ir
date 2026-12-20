/// Window aggregation and padding policy for two-dimensional pooling.
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum Pool {
    Max,
    /// Average over window elements inside the unpadded input.
    Average,
    /// Average over the full window, counting padding as zeros.
    AverageIncludePad,
}

/// NCHW 2D pooling. `pads` is `[top, left, bottom, right]`; padded positions
/// never win a max pool.
#[cfg_attr(g0_ir_benchmark, inline(never))]
// links: DES-NUM-008
// satisfies: REQ-NUM-023
pub fn pool2d<F: Float>(
    input: &[F],
    input_shape: &[usize],
    kernel: [usize; 2],
    strides: [usize; 2],
    pads: [usize; 4],
    pool: Pool,
    output_shape: &[usize],
) -> Vec<F> {
    let (planes, in_height, in_width) = (
        input_shape[0] * input_shape[1],
        input_shape[2],
        input_shape[3],
    );
    let (out_height, out_width) = (output_shape[2], output_shape[3]);
    let mut output = Vec::with_capacity(element_count(output_shape));

    for plane in 0..planes {
        let base = plane * in_height * in_width;
        for out_y in 0..out_height {
            for out_x in 0..out_width {
                let mut accumulator = match pool {
                    Pool::Max => F::NEG_INFINITY,
                    Pool::Average | Pool::AverageIncludePad => F::ZERO,
                };
                let mut count = 0usize;
                for kernel_y in 0..kernel[0] {
                    let y = (out_y * strides[0] + kernel_y) as isize - pads[0] as isize;
                    if y < 0 || y >= in_height as isize {
                        continue;
                    }
                    for kernel_x in 0..kernel[1] {
                        let x = (out_x * strides[1] + kernel_x) as isize - pads[1] as isize;
                        if x < 0 || x >= in_width as isize {
                            continue;
                        }
                        let value = input[base + y as usize * in_width + x as usize];
                        accumulator = match pool {
                            Pool::Max => accumulator.max(value),
                            Pool::Average | Pool::AverageIncludePad => accumulator + value,
                        };
                        count += 1;
                    }
                }
                output.push(match pool {
                    Pool::Max => accumulator,
                    Pool::Average => {
                        if count == 0 {
                            F::ZERO
                        } else {
                            accumulator / F::from_usize(count)
                        }
                    }
                    Pool::AverageIncludePad => accumulator / F::from_usize(kernel[0] * kernel[1]),
                });
            }
        }
    }
    output
}

