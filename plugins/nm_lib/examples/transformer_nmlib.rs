// Run the text_encoder transformer through nm_lib C engine via FFI session.
use g0_ir::TensorValue;
use g0_ir_nm_lib::session::NmLibSession;
use std::time::Instant;

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let graph_path = args
        .get(0)
        .map(|s| s.as_str())
        .unwrap_or("examples/pytorch_transformer/text_encoder.g0-ir.json");

    let t0 = Instant::now();
    let session = NmLibSession::import(std::path::Path::new(graph_path)).unwrap();
    eprintln!("FFI import: {:.1}ms", t0.elapsed().as_secs_f64() * 1000.0);
    eprintln!("inputs: {:?}", session.inputs());

    let ids: Vec<i64> = (0..32).map(|i| (i % 100) as i64).collect();
    let padding: Vec<bool> = (0..32).map(|i| i % 5 != 0).collect();
    let inputs = [
        ("ids", TensorValue::I64(ids.clone())),
        ("padding", TensorValue::Bool(padding.clone())),
    ];

    let out = session.predict_typed(&inputs).unwrap();
    println!("Output len: {} (expect 256)", out.len());
    println!("First 8: {:?}", &out[..8]);

    let iters = 20;
    let t0 = Instant::now();
    for _ in 0..iters {
        std::hint::black_box(
            session
                .predict_typed(std::hint::black_box(&inputs))
                .unwrap(),
        );
    }
    println!(
        "nm_lib FFI: {:.3} ms/inference",
        t0.elapsed().as_secs_f64() * 1000.0 / iters as f64
    );
}
