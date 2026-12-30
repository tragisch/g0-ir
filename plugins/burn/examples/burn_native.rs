//! Run the trained reference models on Burn's Metal backend with fusion.
//!
//! ```sh
//! cargo run --locked --release --features metal --example burn_native -- OUT.json
//! ```
//!
//! The models are retrained deterministically on the flex CPU backend, as in
//! `trained_fixtures`, then moved to the Metal device. The command writes the
//! Metal outputs for the fixture inputs as JSON, keyed by fixture name.

use burn::module::Module;
use burn::prelude::*;
use burn::tensor::DeviceKind;
use serde_json::json;

#[path = "models/mod.rs"]
mod models;

use models::*;

fn data<const D: usize>(tensor: Tensor<D>) -> Vec<f32> {
    tensor.into_data().try_to_vec::<f32>().unwrap()
}

fn main() {
    let output = std::env::args()
        .nth(1)
        .expect("usage: burn_native OUT.json");
    let metal = Device::metal(DeviceKind::DefaultDevice);
    let mlp = trained_mlp().to_device(&metal);
    let cnn = trained_cnn().to_device(&metal);
    let block = trained_block().to_device(&metal);
    let tensor = |values: Vec<f32>, shape: &[usize]| TensorData::new(values, shape.to_vec());
    let x = held_out(5 * 4, 9_001);
    let mlp_y = data(mlp.forward(Tensor::from_data(tensor(x, &MLP_INPUT), &metal)));
    let image = held_out(3 * 64, 9_002);
    let cnn_y = data(cnn.forward(Tensor::from_data(tensor(image, &CNN_INPUT), &metal)));
    let x = held_out(2 * 4 * 8, 9_003);
    let plain = data(block.forward(
        Tensor::from_data(tensor(x.clone(), &BLOCK_INPUT), &metal),
        None,
    ));
    let mask = Tensor::<2, Bool>::from_data(TensorData::new(PADDING.to_vec(), [2, 4]), &metal);
    let masked = data(block.forward(
        Tensor::from_data(tensor(x, &BLOCK_INPUT), &metal),
        Some(mask),
    ));
    let result = json!({
        "device": format!("{metal:?}"),
        "outputs": { "mlp": [mlp_y], "cnn": [cnn_y], "block": [plain], "block_masked": [masked] },
    });
    std::fs::write(
        output,
        serde_json::to_string_pretty(&result).unwrap() + "\n",
    )
    .unwrap();
}
