//! Reference models, synthetic data and deterministic training shared by the
//! fixture generator and the native comparison (`examples/burn_native.rs`).

#![allow(dead_code)]

use burn::module::{Module, ModuleVisitor, Param};
use burn::nn::attention::{MhaInput, MultiHeadAttention, MultiHeadAttentionConfig};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{MaxPool2d, MaxPool2dConfig};
use burn::nn::{
    BatchNorm, BatchNormConfig, Dropout, DropoutConfig, LayerNorm, LayerNormConfig, Linear,
    LinearConfig, PaddingConfig2d, Relu,
};
use burn::optim::{AdamConfig, GradientsParams};
use burn::prelude::*;

pub const SEED: u64 = 20_261_230;
pub const STEPS: usize = 80;
pub const LEARNING_RATE: f64 = 0.01;
/// Fixed before the first comparison run (plan B4); never widened to pass.
pub const TOLERANCE: (f64, f64) = (1e-5, 1e-4);

/// Deterministic values in [-1, 1).
pub fn values(count: usize, seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..count)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

#[derive(Module, Debug)]
pub struct Mlp {
    input: Linear,
    hidden: Linear,
    dropout: Dropout,
    output: Linear,
}

impl Mlp {
    fn new(device: &Device) -> Self {
        Self {
            input: LinearConfig::new(4, 16).init(device),
            hidden: LinearConfig::new(16, 16).init(device),
            dropout: DropoutConfig::new(0.2).init(),
            output: LinearConfig::new(16, 3).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self
            .dropout
            .forward(Relu::new().forward(self.input.forward(x)));
        let x = self
            .dropout
            .forward(Relu::new().forward(self.hidden.forward(x)));
        self.output.forward(x)
    }
}

#[derive(Module, Debug)]
pub struct Cnn {
    conv: Conv2d,
    norm: BatchNorm,
    pool: MaxPool2d,
    dropout: Dropout,
    head: Linear,
}

impl Cnn {
    fn new(device: &Device) -> Self {
        Self {
            conv: Conv2dConfig::new([1, 4], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm: BatchNormConfig::new(4).init(device),
            pool: MaxPool2dConfig::new([2, 2]).init(),
            dropout: DropoutConfig::new(0.2).init(),
            head: LinearConfig::new(4 * 4 * 4, 3).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let x = Relu::new().forward(self.norm.forward(self.conv.forward(x)));
        let x = self.dropout.forward(self.pool.forward(x));
        let [batch, channels, height, width] = x.dims();
        self.head
            .forward(x.reshape([batch, channels * height * width]))
    }
}

#[derive(Module, Debug)]
pub struct Block {
    norm: LayerNorm,
    attention: MultiHeadAttention,
    hidden: Linear,
    output: Linear,
}

impl Block {
    fn new(device: &Device) -> Self {
        Self {
            norm: LayerNormConfig::new(8).init(device),
            attention: MultiHeadAttentionConfig::new(8, 2)
                .with_dropout(0.1)
                .init(device),
            hidden: LinearConfig::new(8, 16).init(device),
            output: LinearConfig::new(16, 8).init(device),
        }
    }

    pub fn forward(&self, x: Tensor<3>, padding: Option<Tensor<2, Bool>>) -> Tensor<3> {
        let mut input = MhaInput::self_attn(self.norm.forward(x.clone()));
        if let Some(padding) = padding {
            input = input.mask_pad(padding);
        }
        let x = x + self.attention.forward(input).context;
        let y = self
            .output
            .forward(Relu::new().forward(self.hidden.forward(x.clone())));
        x + y
    }
}

/// Every float tensor of a module, by module path.
#[derive(Default)]
struct Snapshot {
    stack: Vec<String>,
    tensors: Vec<(String, Vec<f32>)>,
}

impl ModuleVisitor for Snapshot {
    fn enter_module(&mut self, name: &str, _container: &str) {
        self.stack.push(name.to_string());
    }

    fn exit_module(&mut self, _name: &str, _container: &str) {
        self.stack.pop();
    }

    fn visit_float<const D: usize>(&mut self, param: &Param<Tensor<D>>) {
        let data = param.val().into_data().convert::<f32>();
        self.tensors
            .push((self.stack.join("."), data.try_to_vec::<f32>().unwrap()));
    }
}

pub fn snapshot<M: Module>(module: &M) -> Vec<(String, Vec<f32>)> {
    let mut visitor = Snapshot::default();
    module.visit(&mut visitor);
    visitor.tensors
}

fn mse<const D: usize>(output: Tensor<D>, target: Tensor<D>) -> Tensor<1> {
    (output - target).powi_scalar(2).mean()
}

/// Train with Adam and fail unless every tensor changed.
fn train<M, F>(name: &str, model: M, mut loss: F) -> M
where
    M: Module,
    F: FnMut(&M, usize) -> Tensor<1>,
{
    let before = snapshot(&model);
    let mut optimizer = AdamConfig::new().init();
    let mut model = model;
    let mut first = None;
    let mut last = 0.0;
    for step in 0..STEPS {
        let value = loss(&model, step);
        last = f64::from(value.clone().into_scalar::<f32>());
        first.get_or_insert(last);
        let gradients = GradientsParams::from_grads(value.backward(), &model);
        model = optimizer.step(LEARNING_RATE, model, gradients);
    }
    for ((path, old), (_, new)) in before.iter().zip(snapshot(&model)) {
        assert!(old != &new, "{name}: {path} did not change in training");
    }
    eprintln!("{name}: loss {:.5} -> {last:.5}", first.unwrap());
    model.valid()
}

pub const MLP_INPUT: [usize; 2] = [5, 4];
pub const CNN_INPUT: [usize; 4] = [3, 1, 8, 8];
pub const BLOCK_INPUT: [usize; 3] = [2, 4, 8];
pub const PADDING: [bool; 8] = [false, false, false, true, false, false, true, true];

/// Held-out inputs, never used in training.
pub fn held_out(count: usize, seed: u32) -> Vec<f32> {
    values(count, seed)
}

pub fn trained_mlp() -> Mlp {
    let device = Device::flex().autodiff();
    device.seed(SEED);
    let teacher = |x: &[f32]| -> Vec<f32> {
        x.chunks(4)
            .flat_map(|r| [r[0] * r[1] - r[2], (r[3] * 2.0).tanh(), r[0] + r[2] * r[3]])
            .collect()
    };
    train("mlp", Mlp::new(&device), |model, step| {
        let x = values(32 * 4, 100 + step as u32);
        let target = Tensor::<2>::from_data(TensorData::new(teacher(&x), [32, 3]), &device);
        let x = Tensor::<2>::from_data(TensorData::new(x, [32, 4]), &device);
        mse(model.forward(x), target)
    })
}

pub fn trained_cnn() -> Cnn {
    let device = Device::flex().autodiff();
    device.seed(SEED + 1);
    train("cnn", Cnn::new(&device), |model, step| {
        let x = values(16 * 64, 200 + step as u32);
        let target: Vec<f32> = x
            .chunks(64)
            .flat_map(|image| {
                let (top, bottom) = image.split_at(32);
                let mean = |v: &[f32]| v.iter().sum::<f32>() / v.len() as f32;
                [mean(top), mean(bottom), image[27] - image[36]]
            })
            .collect();
        let target = Tensor::<2>::from_data(TensorData::new(target, [16, 3]), &device);
        let x = Tensor::<4>::from_data(TensorData::new(x, [16, 1, 8, 8]), &device);
        mse(model.forward(x), target)
    })
}

pub fn trained_block() -> Block {
    let device = Device::flex().autodiff();
    device.seed(SEED + 2);
    train("block", Block::new(&device), |model, step| {
        let x = values(8 * 4 * 8, 300 + step as u32);
        // Teacher: each position becomes the mean over the sequence.
        let target: Vec<f32> = x
            .chunks(32)
            .flat_map(|sequence| {
                let mut mean = [0.0f32; 8];
                for row in sequence.chunks(8) {
                    for (m, v) in mean.iter_mut().zip(row) {
                        *m += v / 4.0;
                    }
                }
                mean.repeat(4)
            })
            .collect();
        let target = Tensor::<3>::from_data(TensorData::new(target, [8, 4, 8]), &device);
        let x = Tensor::<3>::from_data(TensorData::new(x, [8, 4, 8]), &device);
        mse(model.forward(x, None), target)
    })
}
