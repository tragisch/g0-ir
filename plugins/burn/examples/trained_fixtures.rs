//! Train the reference models in Burn and write the trained-model fixtures.
//!
//! ```sh
//! cargo run --locked --release --example trained_fixtures -- tests/fixtures
//! ```
//!
//! Each model is trained on the flex CPU backend with autodiff, a fixed seed
//! and fixed synthetic data, then captured in its inference form. For each
//! model the command writes `<name>.json` (G0-IR graph with inline weights),
//! `<name>-expected.json` (held-out inputs, Burn CPU outputs, tolerances,
//! provenance and trained running statistics) and `<name>-report.txt` (the
//! capture report). Burn CPU inference is the oracle (DES-BURN-004).

use std::path::{Path, PathBuf};
use std::time::Instant;

use burn::module::Module;
use burn::prelude::*;
use g0_ir_burn::{BURN_VERSION, Captured, Input, capture};
use serde_json::{Value, json};

#[path = "models/mod.rs"]
mod models;

use models::*;

fn tensor_json(name: &str, shape: &[usize], data: &[f32]) -> Value {
    json!({ "name": name, "dtype": "float32", "shape": shape, "data": data })
}

fn bool_json(name: &str, shape: &[usize], data: &[bool]) -> Value {
    json!({ "name": name, "dtype": "bool", "shape": shape, "data": data })
}

struct Fixture<'a> {
    name: &'a str,
    model: &'a str,
    captured: Captured,
    inputs: Vec<Value>,
    outputs: Vec<Value>,
    statistics: Vec<(String, Vec<f32>)>,
}

fn write(directory: &Path, fixture: Fixture) {
    let Fixture {
        name,
        model,
        captured,
        inputs,
        outputs,
        statistics,
    } = fixture;
    std::fs::write(directory.join(format!("{name}.json")), captured.to_json()).unwrap();
    std::fs::write(
        directory.join(format!("{name}-report.txt")),
        captured.report.to_text(),
    )
    .unwrap();
    let statistics: serde_json::Map<String, Value> = statistics
        .into_iter()
        .map(|(path, data)| (path, json!(data)))
        .collect();
    let expected = json!({
        "name": name,
        "model": model,
        "oracle": "Burn CPU inference (flex backend) of the trained model in inference form",
        "tolerance": { "absolute": TOLERANCE.0, "relative": TOLERANCE.1 },
        "provenance": {
            "burn": BURN_VERSION,
            "seed": SEED,
            "steps": STEPS,
            "optimizer": "Adam, default configuration",
            "learning_rate": LEARNING_RATE,
            "loss": "mean squared error against a fixed teacher",
            "data": "xorshift values in [-1, 1), see examples/models/mod.rs",
            "generator": "cargo run --locked --release --example trained_fixtures -- tests/fixtures",
        },
        "running_statistics": statistics,
        "inputs": inputs,
        "outputs": outputs,
    });
    std::fs::write(
        directory.join(format!("{name}-expected.json")),
        serde_json::to_string_pretty(&expected).unwrap() + "\n",
    )
    .unwrap();
}

fn data<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

fn statistics<M: Module>(module: &M) -> Vec<(String, Vec<f32>)> {
    snapshot(module)
        .into_iter()
        .filter(|(path, _)| path.ends_with("running_mean") || path.ends_with("running_var"))
        .collect()
}

fn mlp(directory: &Path) {
    let model = trained_mlp();
    let held_out = held_out(5 * 4, 9_001);
    let cpu = Device::flex();
    let expected = data(model.forward(Tensor::from_data(
        TensorData::new(held_out.clone(), [5, 4]),
        &cpu,
    )));
    let start = Instant::now();
    let captured = capture(
        "mlp",
        &model,
        vec![Input::float32("x", [5, 4], held_out.clone())],
        |model, ports| {
            let x = ports.float::<2>("x")?;
            ports.output_float("y", model.forward(x))
        },
    )
    .unwrap();
    eprintln!("mlp: capture {:.2?}", start.elapsed());
    write(
        directory,
        Fixture {
            name: "mlp",
            model: "Linear 4x16, ReLU, Dropout 0.2, Linear 16x16, ReLU, Dropout 0.2, Linear 16x3",
            captured,
            inputs: vec![tensor_json("x", &[5, 4], &held_out)],
            outputs: vec![tensor_json("y", &[5, 3], &expected)],
            statistics: statistics(&model),
        },
    );
}

fn cnn(directory: &Path) {
    let model = trained_cnn();
    let held_out = held_out(3 * 64, 9_002);
    let cpu = Device::flex();
    let expected = data(model.forward(Tensor::from_data(
        TensorData::new(held_out.clone(), [3, 1, 8, 8]),
        &cpu,
    )));
    let start = Instant::now();
    let captured = capture(
        "cnn",
        &model,
        vec![Input::float32("image", [3, 1, 8, 8], held_out.clone())],
        |model, ports| {
            let image = ports.float::<4>("image")?;
            ports.output_float("logits", model.forward(image))
        },
    )
    .unwrap();
    eprintln!("cnn: capture {:.2?}", start.elapsed());
    write(
        directory,
        Fixture {
            name: "cnn",
            model: "Conv2d 1x4 3x3 padded, BatchNorm 4, ReLU, MaxPool 2x2, Dropout 0.2, Linear 64x3",
            captured,
            inputs: vec![tensor_json("image", &[3, 1, 8, 8], &held_out)],
            outputs: vec![tensor_json("logits", &[3, 3], &expected)],
            statistics: statistics(&model),
        },
    );
}

fn block(directory: &Path) {
    let model = trained_block();
    let held_out = held_out(2 * 4 * 8, 9_003);
    let padding = PADDING.to_vec();
    let cpu = Device::flex();
    let x = || Tensor::<3>::from_data(TensorData::new(held_out.clone(), [2, 4, 8]), &cpu);
    let mask = || Tensor::<2, Bool>::from_data(TensorData::new(padding.clone(), [2, 4]), &cpu);
    let plain = data(model.forward(x(), None));
    let masked = data(model.forward(x(), Some(mask())));
    let start = Instant::now();
    let captured = capture(
        "block",
        &model,
        vec![Input::float32("x", [2, 4, 8], held_out.clone())],
        |model, ports| {
            let x = ports.float::<3>("x")?;
            ports.output_float("y", model.forward(x, None))
        },
    )
    .unwrap();
    eprintln!("block: capture {:.2?}", start.elapsed());
    write(
        directory,
        Fixture {
            name: "block",
            model: "LayerNorm 8, MultiHeadAttention 8/2, ReLU feed-forward 8x16x8, residuals; unmasked",
            captured,
            inputs: vec![tensor_json("x", &[2, 4, 8], &held_out)],
            outputs: vec![tensor_json("y", &[2, 4, 8], &plain)],
            statistics: Vec::new(),
        },
    );
    let start = Instant::now();
    let captured = capture(
        "block_masked",
        &model,
        vec![
            Input::float32("x", [2, 4, 8], held_out.clone()),
            Input::bool("padding", [2, 4], padding.clone()),
        ],
        |model, ports| {
            let x = ports.float::<3>("x")?;
            let padding = ports.bool::<2>("padding")?;
            ports.output_float("y", model.forward(x, Some(padding)))
        },
    )
    .unwrap();
    eprintln!("block_masked: capture {:.2?}", start.elapsed());
    write(
        directory,
        Fixture {
            name: "block_masked",
            model: "The trained block with a key padding mask",
            captured,
            inputs: vec![
                tensor_json("x", &[2, 4, 8], &held_out),
                bool_json("padding", &[2, 4], &padding),
            ],
            outputs: vec![tensor_json("y", &[2, 4, 8], &masked)],
            statistics: Vec::new(),
        },
    );
}

fn main() {
    let directory: PathBuf = std::env::args()
        .nth(1)
        .unwrap_or_else(|| "tests/fixtures".into())
        .into();
    std::fs::create_dir_all(&directory).unwrap();
    mlp(&directory);
    cnn(&directory);
    block(&directory);
}
