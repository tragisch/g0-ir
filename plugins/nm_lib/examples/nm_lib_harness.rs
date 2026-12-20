// Driver for running the Transformer Encoder on nm_lib via its C-API (FFI session).
//
// Usage: nm_lib_harness <text_encoder.g0-ir.json> [iterations] [--raw]
// Build: cargo build --release -p g0-ir-nm_lib --features ffi --example nm_lib_harness

use std::io::Read;
use std::path::PathBuf;
use std::time::Instant;

use g0_ir::serialization::json;
use g0_ir::TensorValue;
use g0_ir_nm_lib::session::{write_model_dir_with_weights_root, NmLibSession};

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let document = PathBuf::from(&args[0]);
    let iterations: usize = args
        .get(1)
        .filter(|arg| !arg.starts_with("--"))
        .map_or(0, |n| n.parse().unwrap());
    let session = if args.iter().any(|arg| arg == "--raw") {
        NmLibSession::import(&document).unwrap()
    } else {
        let graph = json::from_json(&std::fs::read_to_string(&document).unwrap()).unwrap();
        let root = document.parent().unwrap();
        let dir = root.join("build/nm_lib_model");
        write_model_dir_with_weights_root(&graph, root, &dir).unwrap();
        NmLibSession::load(&dir).unwrap()
    };

    let mut input = String::new();
    std::io::stdin().read_to_string(&mut input).unwrap();
    let lines: Vec<&str> = input.lines().filter(|l| !l.trim().is_empty()).collect();
    for pair in lines.chunks(2) {
        let ids: Vec<i64> = pair[0]
            .split_whitespace()
            .map(|v| v.parse().unwrap())
            .collect();
        let padding: Vec<bool> = pair[1].split_whitespace().map(|v| v == "1").collect();
        let inputs = [
            ("ids", TensorValue::I64(ids)),
            ("padding", TensorValue::Bool(padding)),
        ];
        let logits = session.predict_typed(&inputs).unwrap();
        let text: Vec<String> = logits.iter().map(|v| format!("{v:e}")).collect();
        println!("{}", text.join(" "));
        if iterations > 0 {
            let start = Instant::now();
            for _ in 0..iterations {
                std::hint::black_box(
                    session
                        .predict_typed(std::hint::black_box(&inputs))
                        .unwrap(),
                );
            }
            let micros = start.elapsed().as_secs_f64() * 1e6 / iterations as f64;
            eprintln!("{micros:.1}");
        }
    }
}
