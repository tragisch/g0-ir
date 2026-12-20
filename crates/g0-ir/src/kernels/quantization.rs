/// Which scale and zero point a quantized element uses (see
/// [`dequantize_linear`]).
#[derive(Clone, Copy, Debug, Eq, PartialEq)]
pub enum QuantGranularity {
    PerTensor,
    /// One parameter per index of `axis`.
    PerChannel(usize),
    /// One parameter per `block_size` consecutive indices of `axis`
    /// (`PerBlock(axis, block_size)`), for every other coordinate.
    PerBlock(usize, usize),
}

/// Unpacks linearly quantized storage and returns `(q - zero_point) * scale`
/// per element, in row-major order.
///
/// `bits` is 4 or 8. Four-bit elements are packed two per byte: element
/// `2 * i` in the low nibble, `2 * i + 1` in the high nibble; when
/// `element_count` is odd the last high nibble is ignored. `signed` reads
/// two's-complement values (`-8..=7`, `-128..=127`). An empty `zero_points`
/// means zero everywhere (symmetric quantization).
#[allow(clippy::too_many_arguments)]
// links: DES-QNT-002
// satisfies: REQ-QNT-004
// satisfies: REQ-QNT-005
pub fn dequantize_linear(
    bytes: &[u8],
    element_count: usize,
    shape: &[usize],
    bits: u32,
    signed: bool,
    granularity: QuantGranularity,
    scales: &[f32],
    zero_points: &[i32],
) -> Vec<f32> {
    let mut quantized = Vec::with_capacity(element_count);
    if bits == 4 {
        let nibble = |value: u8| -> i32 {
            if signed {
                (((value & 0x0f) as i8) << 4 >> 4) as i32
            } else {
                i32::from(value & 0x0f)
            }
        };
        for &byte in bytes {
            if quantized.len() < element_count {
                quantized.push(nibble(byte));
            }
            if quantized.len() < element_count {
                quantized.push(nibble(byte >> 4));
            }
        }
    } else {
        for &byte in bytes.iter().take(element_count) {
            quantized.push(if signed {
                i32::from(byte as i8)
            } else {
                i32::from(byte)
            });
        }
    }

    let inner_stride = |axis: usize| -> usize { shape[axis + 1..].iter().product() };
    quantized
        .into_iter()
        .enumerate()
        .map(|(index, q)| {
            let parameter = match granularity {
                QuantGranularity::PerTensor => 0,
                QuantGranularity::PerChannel(axis) => (index / inner_stride(axis)) % shape[axis],
                QuantGranularity::PerBlock(axis, block_size) => {
                    let inner = inner_stride(axis);
                    let inner_coord = index % inner;
                    let axis_dim = shape[axis];
                    let axis_coord = (index / inner) % axis_dim;
                    let outer_coord = index / (inner * axis_dim);
                    let blocks_per_axis = axis_dim.div_ceil(block_size);
                    (outer_coord * blocks_per_axis + axis_coord / block_size) * inner + inner_coord
                }
            };
            let zero_point = zero_points.get(parameter).copied().unwrap_or(0);
            (q - zero_point) as f32 * scales[parameter]
        })
        .collect()
}
