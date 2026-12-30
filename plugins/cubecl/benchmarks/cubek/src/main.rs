//! Isolated cubek 0.3.1 evaluation. Uses the same FP32 trained fixture.
//! Build in an isolated Cargo project with native Metal (see benchmarks/README.md).
use cubecl::prelude::*;
use cubecl::std::tensor::TensorHandle;
use cubek_matmul::{definition::MatmulElems, launch::launch_ref, strategy::Strategy};
use cubek_std::InputBinding;
use std::time::Instant;

#[cube(launch_unchecked)]
fn epilogue(mm: &[f32], b: &[f32], y: &mut [f32], #[comptime] n: usize) {
    let i = ABSOLUTE_POS;
    if i < y.len() {
        let v = mm[i] + b[i % n];
        y[i] = if v > 0.0 { v } else { 0.0f32 };
    }
}

fn load(name: &str) -> Vec<f32> {
    std::fs::read(format!("{name}.bin"))
        .unwrap()
        .chunks_exact(4)
        .map(|v| f32::from_le_bytes(v.try_into().unwrap()))
        .collect()
}
fn main() -> Result<(), Box<dyn std::error::Error>> {
    let (x, w, b, expected) = (load("x"), load("w"), load("b"), load("expected"));
    let n = b.len();
    let k = w.len() / n;
    let m = x.len() / k;
    let start = Instant::now();
    let client = cubecl::Device::metal(Default::default())?.client();
    let dtype = f32::elem_type_native();
    let lhs = TensorHandle::new_contiguous([m, k], client.empty(x.len() * 4), dtype);
    let rhs =
        TensorHandle::new_contiguous([k, n], client.create_from_slice(f32::as_bytes(&w)), dtype);
    let mm = TensorHandle::new_contiguous([m, n], client.empty(m * n * 4), dtype);
    let bias = client.create_from_slice(f32::as_bytes(&b));
    let out = client.empty(m * n * 4);
    cubecl::future::block_on(client.sync_buffers(&[
        lhs.handle.clone(),
        rhs.handle.clone(),
        bias.clone(),
    ]))?;
    println!("setup {}", start.elapsed().as_nanos());
    for i in 0..111 {
        let t = Instant::now();
        client.write(
            &lhs.handle,
            cubecl::bytes::Bytes::from_bytes_vec(f32::as_bytes(&x).to_vec()),
        );
        let mut dtypes = MatmulElems::from_single_dtype(dtype);
        launch_ref(
            &Strategy::Auto,
            &client,
            InputBinding::Normal(lhs.clone().binding(), dtype),
            InputBinding::Normal(rhs.clone().binding(), dtype),
            mm.clone().binding(),
            &mut dtypes,
        )
        .map_err(|e| format!("{e:?}"))?;
        unsafe {
            epilogue::launch_unchecked(
                &client,
                CubeCount::Static((m * n).div_ceil(64) as u32, 1, 1),
                CubeDim::new_1d(64),
                BufferArg::from_raw_parts(mm.handle.clone(), m * n),
                BufferArg::from_raw_parts(bias.clone(), n),
                BufferArg::from_raw_parts(out.clone(), m * n),
                n,
            );
        }
        cubecl::future::block_on(client.sync_buffers(&[out.clone()]))?;
        let bytes = client.read_one(out.clone())?;
        let values = f32::from_bytes(&bytes).to_vec();
        let ns = t.elapsed().as_nanos();
        let mut err = 0f32;
        for (&a, &b) in values.iter().zip(&expected) {
            assert!(
                a.is_finite() && (a - b).abs() <= 1e-4 + 1e-4 * b.abs(),
                "{a} {b}"
            );
            err = err.max((a - b).abs());
        }
        assert_eq!(values.len(), expected.len());
        println!("{i} {ns} {err}");
    }
    Ok(())
}
