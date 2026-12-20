/// NCHW / OIHW grouped 2D convolution, naive fallback for groups/dilations.
#[allow(clippy::too_many_arguments)]
// links: DES-NUM-006
// satisfies: REQ-NUM-017
// satisfies: REQ-NUM-018
// satisfies: REQ-NUM-020
// links: DES-NUM-008
// satisfies: REQ-NUM-023
fn conv2d_naive<F: Float>(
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
    let (batch, in_channels, in_height, in_width) = (
        input_shape[0],
        input_shape[1],
        input_shape[2],
        input_shape[3],
    );
    let (out_channels, group_in_channels, kernel_height, kernel_width) = (
        weights_shape[0],
        weights_shape[1],
        weights_shape[2],
        weights_shape[3],
    );
    let (out_height, out_width) = (output_shape[2], output_shape[3]);
    let group_out_channels = out_channels / groups;
    let mut output = vec![F::ZERO; element_count(output_shape)];

    for n in 0..batch {
        for out_channel in 0..out_channels {
            let group = out_channel / group_out_channels;
            let initial = bias.map_or(F::ZERO, |bias| bias[out_channel]);
            for out_y in 0..out_height {
                for out_x in 0..out_width {
                    let mut sum = initial.to_f64();
                    for group_channel in 0..group_in_channels {
                        let in_channel = group * group_in_channels + group_channel;
                        let input_plane = (n * in_channels + in_channel) * in_height * in_width;
                        let weight_plane = (out_channel * group_in_channels + group_channel)
                            * kernel_height
                            * kernel_width;
                        for kernel_y in 0..kernel_height {
                            let y = (out_y * strides[0] + kernel_y * dilations[0]) as isize
                                - pads[0] as isize;
                            if y < 0 || y >= in_height as isize {
                                continue;
                            }
                            for kernel_x in 0..kernel_width {
                                let x = (out_x * strides[1] + kernel_x * dilations[1]) as isize
                                    - pads[1] as isize;
                                if x < 0 || x >= in_width as isize {
                                    continue;
                                }
                                let product = input
                                    [input_plane + y as usize * in_width + x as usize]
                                    * weights[weight_plane + kernel_y * kernel_width + kernel_x];
                                sum += product.to_f64();
                            }
                        }
                    }
                    output[((n * out_channels + out_channel) * out_height + out_y) * out_width
                        + out_x] = F::from_f64(sum);
                }
            }
        }
    }
    output
}

