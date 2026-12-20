// Run MNIST through the actual nm_lib C engine via FFI session.
// Build: NM_LIB_STATIC_DIR=/path/to/nm_lib/ffi cargo build --release -p g0-ir-nm_lib --features ffi --example mnist_nmlib

use std::fs;
use std::time::Instant;

use g0_ir_nm_lib::session::NmLibSession;

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args: Vec<_> = std::env::args_os().skip(1).collect();
    let [graph, inputs, labels] = args.as_slice() else {
        return Err("usage: mnist_nmlib GRAPH.json INPUTS.bin LABELS.bin".into());
    };
    let data = fs::read(inputs)?;
    let labels = fs::read(labels)?;
    if labels.is_empty() || data.len() != labels.len() * 784 * 4 || labels.iter().any(|&v| v > 9) {
        return Err("expected 784 little-endian f32 values per label (0..9)".into());
    }
    let session = NmLibSession::import(std::path::Path::new(graph))?;
    println!("Input shape: {:?}", session.input_shape());

    let input: Vec<f32> = data
        .chunks_exact(4)
        .map(|b| f32::from_le_bytes([b[0], b[1], b[2], b[3]]))
        .collect();
    println!(
        "Loaded {} values ({} images)",
        input.len(),
        input.len() / 784
    );

    let start = Instant::now();
    let out = session.predict(&input)?;
    let elapsed = start.elapsed();

    if out.len() != labels.len() * 10 {
        return Err("expected ten predictions per image".into());
    }
    let mut correct = 0;
    for (i, &label) in labels.iter().enumerate() {
        let slice = &out[i * 10..(i + 1) * 10];
        let pred = slice
            .iter()
            .enumerate()
            .max_by(|a, b| a.1.partial_cmp(b.1).unwrap())
            .map(|(j, _)| j)
            .unwrap();
        if pred == label as usize {
            correct += 1;
        }
        if i < 5 {
            println!(
                "Image {i}: predicted={pred}, label={}, probs={:?}",
                label,
                slice.iter().map(|v| format!("{v:.4}")).collect::<Vec<_>>()
            );
        }
    }
    println!(
        "\nMNIST Accuracy (nm_lib FFI session): {correct}/{} = {:.2}%",
        labels.len(),
        100.0 * correct as f32 / labels.len() as f32
    );
    println!("Inference time: {:?}", elapsed);
    Ok(())
}
