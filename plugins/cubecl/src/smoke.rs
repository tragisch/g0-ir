use cubecl::{metal::MetalDevice, prelude::*};

#[cube(launch_unchecked)]
fn add(x: &[f32], y: &[f32], output: &mut [f32]) {
    let i = ABSOLUTE_POS;
    if i < output.len() {
        output[i] = x[i] + y[i];
    }
}

pub fn run(index: u16) -> Result<(), Box<dyn std::error::Error>> {
    let device = cubecl::Device::metal(MetalDevice::IntegratedGpu(usize::from(index)))?;
    let client = device.client();
    const N: usize = 129;
    let x: Vec<_> = (0..N).map(|i| (i as f32 - 64.0) / 8.0).collect();
    let y: Vec<_> = (0..N).map(|i| (i % 7) as f32 / 4.0).collect();
    let output = client.empty(N * size_of::<f32>());
    // All three buffers have N elements. Excess threads exit in the kernel.
    unsafe {
        add::launch_unchecked(
            &client,
            CubeCount::Static(N.div_ceil(64) as u32, 1, 1),
            CubeDim::new_1d(64),
            BufferArg::from_raw_parts(client.create_from_slice(f32::as_bytes(&x)), N),
            BufferArg::from_raw_parts(client.create_from_slice(f32::as_bytes(&y)), N),
            BufferArg::from_raw_parts(output.clone(), N),
        );
    }
    let bytes = client.read_one(output)?;
    let actual = f32::from_bytes(&bytes);
    let expected: Vec<_> = x.iter().zip(&y).map(|(a, b)| a + b).collect();
    if actual != expected {
        return Err("Metal smoke output differs from FP32 reference".into());
    }
    println!(
        "runtime={} device={} index={} exact={N}",
        client.name(),
        client.properties().identity.name,
        index
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    // verifies: REQ-CUBECL-001
    // verifies: REQ-CUBECL-007
    // libtest-module: tests
    #[test]
    fn native_metal_add_matches_reference() {
        run(0).unwrap();
    }

    // verifies: REQ-CUBECL-001
    // libtest-module: tests
    #[test]
    fn unavailable_metal_device_is_reported() {
        let error = run(u16::MAX).unwrap_err();
        assert!(
            error
                .downcast_ref::<cubecl::device::DeviceUnavailable>()
                .is_some(),
            "{error}"
        );
    }
}
