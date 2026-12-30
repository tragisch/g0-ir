//! Burn models captured on the capture device and run by the G0-IR reference
//! executor, compared with the same model run on Burn's flex CPU backend.

use burn::module::{Module, Param};
use burn::nn::attention::{MhaInput, MultiHeadAttention, MultiHeadAttentionConfig};
use burn::nn::conv::{Conv2d, Conv2dConfig};
use burn::nn::pool::{AvgPool2d, AvgPool2dConfig, MaxPool2d, MaxPool2dConfig};
use burn::nn::{
    BatchNorm, BatchNormConfig, Dropout, DropoutConfig, Embedding, EmbeddingConfig, LayerNorm,
    LayerNormConfig, Linear, LinearConfig, PaddingConfig2d, Relu,
};
use burn::prelude::*;
use burn::tensor::activation;
use g0_ir::{FileWeightResolver, ReferenceExecutor, TensorValue};
use g0_ir_burn::{BurnError, Input, capture};

fn values(count: usize, seed: u32) -> Vec<f32> {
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

fn cpu() -> Device {
    Device::flex()
}

fn floats(data: TensorData) -> TensorValue {
    match data.dtype() {
        burn::tensor::DType::F32 => TensorValue::F32(data.try_to_vec::<f32>().unwrap()),
        burn::tensor::DType::I64 | burn::tensor::DType::I32 => {
            TensorValue::I64(data.convert::<i64>().try_to_vec::<i64>().unwrap())
        }
        burn::tensor::DType::Bool(_) => TensorValue::Bool(data.try_to_vec::<bool>().unwrap()),
        other => panic!("unexpected dtype {other:?}"),
    }
}

fn reference(graph: &g0_ir::Graph, inputs: &[(&str, TensorValue)]) -> Vec<TensorValue> {
    ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_outputs(inputs)
        .unwrap()
}

fn assert_close(name: &str, expected: &TensorValue, actual: &TensorValue, tolerance: f32) {
    match (expected, actual) {
        (TensorValue::F32(e), TensorValue::F32(a)) => {
            assert_eq!(e.len(), a.len(), "{name}: length");
            for (i, (x, y)) in e.iter().zip(a).enumerate() {
                assert!(
                    (x - y).abs() <= tolerance * (1.0 + x.abs()),
                    "{name}[{i}]: Burn {x}, G0-IR {y}"
                );
            }
        }
        (e, a) => assert_eq!(e, a, "{name}"),
    }
}

#[derive(Module, Debug)]
struct Mlp {
    layers: Vec<Linear>,
    dropout: Dropout,
    activation: Relu,
}

impl Mlp {
    fn new(device: &Device) -> Self {
        Self {
            layers: vec![
                LinearConfig::new(4, 8).init(device),
                LinearConfig::new(8, 3).with_bias(false).init(device),
            ],
            dropout: DropoutConfig::new(0.5).init(),
            activation: Relu::new(),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let mut x = x;
        for (i, layer) in self.layers.iter().enumerate() {
            x = layer.forward(x);
            if i + 1 < self.layers.len() {
                x = self.dropout.forward(self.activation.forward(x));
            }
        }
        x
    }
}

fn capture_mlp(model: &Mlp, x: &[f32]) -> Result<g0_ir_burn::Captured, BurnError> {
    capture(
        "mlp",
        model,
        vec![Input::float32("x", [2, 4], x.to_vec())],
        |model, ports| {
            let x = ports.float::<2>("x")?;
            ports.output_float("y", model.forward(x))
        },
    )
}

// verifies: REQ-BURN-002
// clarifies: REQ-BURN-003
#[test]
fn mlp_with_dropout_matches_burn() {
    let model = Mlp::new(&cpu());
    let x = values(8, 1);
    let captured = capture_mlp(&model, &x).unwrap();
    let graph = &captured.graph;
    assert_eq!(graph.inputs.len(), 1);
    assert_eq!(graph.values[graph.inputs[0].0].tensor.shape, vec![2, 4]);
    assert_eq!(graph.values[graph.outputs[0].0].name.as_deref(), Some("y"));
    let expected = floats(
        model
            .forward(Tensor::<2>::from_data(
                TensorData::new(x.clone(), [2, 4]),
                &cpu(),
            ))
            .into_data(),
    );
    let actual = reference(graph, &[("x", TensorValue::F32(x))]);
    assert_close("mlp", &expected, &actual[0], 1e-5);
}

// verifies: REQ-BURN-002
#[test]
fn the_same_model_captures_to_identical_json() {
    let model = Mlp::new(&cpu());
    let x = values(8, 2);
    let first = capture_mlp(&model, &x).unwrap().to_json();
    let second = capture_mlp(&model, &values(8, 3)).unwrap().to_json();
    assert_eq!(first, second);
}

// verifies: REQ-BURN-004
#[test]
fn parameters_are_named_by_module_path() {
    let model = Mlp::new(&cpu());
    let captured = capture_mlp(&model, &values(8, 4)).unwrap();
    let paths: Vec<_> = captured
        .report
        .parameters
        .iter()
        .map(|p| p.paths[0].as_str())
        .collect();
    assert_eq!(
        paths,
        ["layers.0.weight", "layers.0.bias", "layers.1.weight"]
    );
    let names: Vec<_> = captured
        .graph
        .values
        .iter()
        .filter(|v| v.data.is_some())
        .filter_map(|v| v.name.clone())
        .collect();
    for path in paths {
        assert!(
            names.iter().any(|name| name == path),
            "{path} missing in {names:?}"
        );
    }
    let weight = &captured.report.parameters[0];
    assert_eq!(weight.param_id, model.layers[0].weight.id.to_string());
    assert_eq!(weight.shape, vec![4, 8]);
    assert!(captured.report.unused.is_empty());
    assert!(
        captured
            .report
            .to_text()
            .contains("parameter layers.0.weight ")
    );
}

#[derive(Module, Debug)]
struct Cnn {
    conv: Conv2d,
    norm: BatchNorm,
    pool: MaxPool2d,
    average: AvgPool2d,
    head: Linear,
}

impl Cnn {
    fn new(device: &Device) -> Self {
        Self {
            conv: Conv2dConfig::new([1, 2], [3, 3])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init(device),
            norm: BatchNormConfig::new(2).init(device),
            pool: MaxPool2dConfig::new([2, 2]).init(),
            average: AvgPool2dConfig::new([3, 3])
                .with_strides([1, 1])
                .with_padding(PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_count_include_pad(false)
                .init(),
            head: LinearConfig::new(2 * 4 * 4, 2).init(device),
        }
    }

    fn forward(&self, x: Tensor<4>) -> Tensor<2> {
        let x = Relu::new().forward(self.norm.forward(self.conv.forward(x)));
        let x = self.average.forward(self.pool.forward(x));
        let [batch, channels, height, width] = x.dims();
        self.head
            .forward(x.reshape([batch, channels * height * width]))
    }
}

/// Give the batch norm non-trivial statistics, as a trained model has.
fn trained_norm(norm: BatchNorm) -> BatchNorm {
    let device = cpu();
    let mut norm = norm;
    norm.running_mean =
        burn::module::RunningState::new(Tensor::<1>::from_data([0.25, -0.5], &device));
    norm.running_var =
        burn::module::RunningState::new(Tensor::<1>::from_data([1.5, 0.75], &device));
    norm.gamma = Param::from_tensor(Tensor::<1>::from_data([1.25, 0.5], &device));
    norm.beta = Param::from_tensor(Tensor::<1>::from_data([0.1, -0.2], &device));
    norm
}

// clarifies: REQ-BURN-003
// verifies: REQ-BURN-004
#[test]
fn cnn_with_batch_norm_and_pools_matches_burn() {
    let mut model = Cnn::new(&cpu());
    model.norm = trained_norm(model.norm);
    let x = values(2 * 64, 5);
    let captured = capture(
        "cnn",
        &model,
        vec![Input::float32("image", [2, 1, 8, 8], x.clone())],
        |model, ports| {
            let image = ports.float::<4>("image")?;
            ports.output_float("logits", model.forward(image))
        },
    )
    .unwrap();
    let paths: Vec<_> = captured
        .report
        .parameters
        .iter()
        .map(|p| p.paths[0].clone())
        .collect();
    for path in [
        "conv.weight",
        "conv.bias",
        "norm.gamma",
        "norm.beta",
        "norm.running_mean",
        "norm.running_var",
        "head.weight",
    ] {
        assert!(
            paths.iter().any(|p| p == path),
            "{path} missing in {paths:?}"
        );
    }
    let expected = floats(
        model
            .forward(Tensor::<4>::from_data(
                TensorData::new(x.clone(), [2, 1, 8, 8]),
                &cpu(),
            ))
            .into_data(),
    );
    let actual = reference(&captured.graph, &[("image", TensorValue::F32(x))]);
    assert_close("cnn", &expected, &actual[0], 1e-4);
}

#[derive(Module, Debug)]
struct Block {
    norm: LayerNorm,
    attention: MultiHeadAttention,
    shared: Linear,
}

impl Block {
    fn new(device: &Device) -> Self {
        Self {
            norm: LayerNormConfig::new(8).init(device),
            attention: MultiHeadAttentionConfig::new(8, 2).init(device),
            shared: LinearConfig::new(8, 8).init(device),
        }
    }

    fn forward(&self, x: Tensor<3>, padding: Tensor<2, Bool>) -> Tensor<3> {
        let normalized = self.norm.forward(x.clone());
        let attended = self
            .attention
            .forward(MhaInput::self_attn(normalized).mask_pad(padding))
            .context;
        let y = x + attended;
        // The same layer twice: one shared parameter.
        self.shared
            .forward(activation::gelu(self.shared.forward(y)))
    }
}

// clarifies: REQ-BURN-003
// verifies: REQ-BURN-004
#[test]
fn attention_block_with_mask_and_shared_layer_matches_burn() {
    let model = Block::new(&cpu());
    let x = values(2 * 3 * 8, 6);
    let padding = vec![false, false, true, false, false, false];
    let captured = capture(
        "block",
        &model,
        vec![
            Input::float32("x", [2, 3, 8], x.clone()),
            Input::bool("padding", [2, 3], padding.clone()),
        ],
        |model, ports| {
            let x = ports.float::<3>("x")?;
            let padding = ports.bool::<2>("padding")?;
            ports.output_float("y", model.forward(x, padding))
        },
    )
    .unwrap();
    let shared: Vec<_> = captured
        .report
        .parameters
        .iter()
        .filter(|p| p.paths[0].starts_with("shared."))
        .collect();
    assert_eq!(shared.len(), 2, "shared weight and bias appear once each");
    let expected = floats(
        model
            .forward(
                Tensor::<3>::from_data(TensorData::new(x.clone(), [2, 3, 8]), &cpu()),
                Tensor::<2, Bool>::from_data(TensorData::new(padding.clone(), [2, 3]), &cpu()),
            )
            .into_data(),
    );
    let actual = reference(
        &captured.graph,
        &[
            ("x", TensorValue::F32(x)),
            ("padding", TensorValue::Bool(padding)),
        ],
    );
    assert_close("block", &expected, &actual[0], 1e-4);
}

#[derive(Module, Debug)]
struct Tokens {
    embedding: Embedding,
    unused: Linear,
}

// verifies: REQ-BURN-002
// clarifies: REQ-BURN-003
// verifies: REQ-BURN-004
#[test]
fn embedding_and_tensor_operations_match_burn() {
    let model = Tokens {
        embedding: EmbeddingConfig::new(10, 4).init(&cpu()),
        unused: LinearConfig::new(4, 4).init(&cpu()),
    };
    let tokens = vec![1i64, 7, 3, 3, 0, 9];
    let x = values(2 * 3 * 4, 7);
    let forward = |model: &Tokens, tokens: Tensor<2, Int>, x: Tensor<3>| {
        let embedded = model.embedding.forward(tokens.clone());
        let mixed = embedded.clone() * x.clone() + x.clone().exp() - 0.5;
        let a = activation::sigmoid(mixed.clone()) / (mixed.clone().abs() + 1.0);
        let b = activation::softmax(a.clone().tanh(), 2).sqrt();
        let c = mixed.clone().clamp(-0.5, 0.5).powf_scalar(2.0) + x.clone().sin() * x.clone().cos();
        let d = Tensor::cat(
            vec![a.slice([0..2, 1..3, 0..4]), b.slice([0..2, 0..2, 0..4])],
            1,
        );
        let e = d.swap_dims(1, 2).permute([0, 2, 1]);
        let mask = x.clone().greater_elem(0.25);
        let square = Tensor::cat(
            vec![mask.clone(), mask.clone().slice([0..2, 0..1, 0..4])],
            1,
        );
        let f = e.mask_fill(square.bool_not(), -1.0);
        let g = c.mean_dim(2) + mixed.clone().sum_dim(2) - mixed.clone().max_dim(2);
        let h = ((x.clone().abs() + 1.0).log() + g.expand([2, 3, 4])).sum();
        let index = mixed.clone().argmax(2);
        let selected = x
            .clone()
            .select(2, Tensor::<1, Int>::from_data([3i64, 0], &x.device()));
        let both = mask
            .slice([0..2, 0..3, 0..2])
            .bool_and(selected.lower_equal_elem(0.0));
        let tokens_float = tokens.float() * 0.1;
        (f, h, index, both, tokens_float)
    };
    let captured = capture(
        "tokens",
        &model,
        vec![
            Input::int64("tokens", [2, 3], tokens.clone()),
            Input::float32("x", [2, 3, 4], x.clone()),
        ],
        |model, ports| {
            let tokens = ports.int::<2>("tokens")?;
            let x = ports.float::<3>("x")?;
            let (f, h, index, mask, tokens_float) = forward(model, tokens, x);
            ports.output_float("f", f)?;
            ports.output_float("h", h)?;
            ports.output_int("index", index)?;
            ports.output_bool("mask", mask)?;
            ports.output_float("tokens_float", tokens_float)
        },
    )
    .unwrap();
    let unused: Vec<_> = captured
        .report
        .unused
        .iter()
        .map(|p| p.paths[0].as_str())
        .collect();
    assert_eq!(unused, ["unused.weight", "unused.bias"]);
    let (f, h, index, mask, tokens_float) = forward(
        &model,
        Tensor::<2, Int>::from_data(TensorData::new(tokens.clone(), [2, 3]), &cpu()),
        Tensor::<3>::from_data(TensorData::new(x.clone(), [2, 3, 4]), &cpu()),
    );
    let expected = [
        floats(f.into_data()),
        floats(h.into_data()),
        floats(index.into_data()),
        floats(mask.into_data()),
        floats(tokens_float.into_data()),
    ];
    let actual = reference(
        &captured.graph,
        &[
            ("tokens", TensorValue::I64(tokens)),
            ("x", TensorValue::F32(x)),
        ],
    );
    for (i, (e, a)) in expected.iter().zip(&actual).enumerate() {
        assert_close(&format!("output {i}"), e, a, 1e-4);
    }
}

// verifies: REQ-BURN-006
#[test]
fn a_module_on_an_autodiff_device_is_rejected() {
    let model = Mlp::new(&Device::flex().autodiff());
    let error = capture_mlp(&model, &values(8, 8)).unwrap_err();
    assert_eq!(error, BurnError::AutodiffModule);
    assert!(error.to_string().contains("valid()"));
}

// clarifies: REQ-BURN-003
#[test]
fn an_operation_outside_the_profile_is_rejected_with_its_position() {
    let model = Mlp::new(&cpu());
    let error = capture(
        "leaky",
        &model,
        vec![Input::float32("x", [2, 4], values(8, 9))],
        |model, ports| {
            let x = ports.float::<2>("x")?;
            ports.output_float("y", activation::leaky_relu(model.forward(x), 0.1))
        },
    )
    .unwrap_err();
    let BurnError::Unsupported {
        operation, reason, ..
    } = &error
    else {
        panic!("unexpected error {error}");
    };
    assert_eq!(operation, "Activation.LeakyRelu");
    assert!(reason.contains("LeakyRelu"), "{reason}");
    assert!(
        error
            .to_string()
            .starts_with("Burn operation Activation.LeakyRelu at position ")
    );
}

// clarifies: REQ-BURN-003
#[test]
fn unsupported_attributes_are_rejected() {
    #[derive(Module, Debug)]
    struct Ceil {
        pool: MaxPool2d,
    }
    let model = Ceil {
        pool: MaxPool2dConfig::new([2, 2]).with_ceil_mode(true).init(),
    };
    let error = capture(
        "ceil",
        &model,
        vec![Input::float32("x", [1, 1, 5, 5], values(25, 10))],
        |model, ports| {
            let x = ports.float::<4>("x")?;
            ports.output_float("y", model.pool.forward(x))
        },
    )
    .unwrap_err();
    assert!(error.to_string().contains("ceil_mode = true"), "{error}");
}

// verifies: REQ-BURN-002
#[test]
fn port_errors_name_the_port() {
    let model = Mlp::new(&cpu());
    let input = || vec![Input::float32("x", [2, 4], values(8, 11))];
    let unknown = capture("p", &model, input(), |_, ports| {
        ports.float::<2>("z").map(|_| ())
    })
    .unwrap_err();
    assert_eq!(unknown, BurnError::UnknownPort("z".into()));
    let rank = capture("p", &model, input(), |_, ports| {
        ports.float::<3>("x").map(|_| ())
    })
    .unwrap_err();
    assert!(
        matches!(rank, BurnError::InvalidPort { ref port, .. } if port == "x"),
        "{rank}"
    );
    let kind = capture("p", &model, input(), |_, ports| {
        ports.int::<2>("x").map(|_| ())
    })
    .unwrap_err();
    assert!(
        matches!(kind, BurnError::InvalidPort { ref port, .. } if port == "x"),
        "{kind}"
    );
    let unused = capture("p", &model, input(), |_, ports| {
        let y = Tensor::<2>::zeros([1, 1], ports.device());
        ports.output_float("y", y)
    })
    .unwrap_err();
    assert_eq!(unused, BurnError::UnusedInput("x".into()));
    let none = capture("p", &model, input(), |_, ports| {
        ports.float::<2>("x").map(|_| ())
    })
    .unwrap_err();
    assert_eq!(none, BurnError::NoOutputs);
    let twice = capture("p", &model, input(), |model, ports| {
        let x = ports.float::<2>("x")?;
        let y = model.forward(x);
        ports.output_float("y", y.clone())?;
        ports.output_float("y", y)
    })
    .unwrap_err();
    assert_eq!(twice, BurnError::DuplicatePort("y".into()));
    let consumed = capture("p", &model, input(), |_, ports| {
        ports.float::<2>("x")?;
        ports.float::<2>("x").map(|_| ())
    })
    .unwrap_err();
    assert_eq!(consumed, BurnError::ConsumedPort("x".into()));
    let duplicate = capture(
        "p",
        &model,
        vec![
            Input::float32("x", [1], vec![0.0]),
            Input::float32("x", [1], vec![0.0]),
        ],
        |_, _| Ok(()),
    )
    .unwrap_err();
    assert_eq!(duplicate, BurnError::DuplicatePort("x".into()));
}

// verifies: REQ-BURN-002
#[test]
fn one_value_can_feed_two_outputs() {
    let model = Mlp::new(&cpu());
    let x = values(8, 12);
    let captured = capture(
        "two",
        &model,
        vec![Input::float32("x", [2, 4], x.clone())],
        |model, ports| {
            let x = ports.float::<2>("x")?;
            let y = model.forward(x.clone());
            ports.output_float("y", y.clone())?;
            ports.output_float("z", y)?;
            ports.output_float("same", x)
        },
    )
    .unwrap();
    let outputs = reference(&captured.graph, &[("x", TensorValue::F32(x.clone()))]);
    assert_eq!(outputs[0], outputs[1]);
    assert_eq!(outputs[2], TensorValue::F32(x));
    let names: Vec<_> = captured
        .graph
        .outputs
        .iter()
        .map(|o| captured.graph.values[o.0].name.clone().unwrap())
        .collect();
    assert_eq!(names, ["y", "z", "same"]);
}

// verifies: REQ-BURN-005
#[test]
fn parameters_move_to_a_weight_package_by_module_path() {
    let model = Mlp::new(&cpu());
    let x = values(8, 13);
    let captured = capture_mlp(&model, &x).unwrap();
    let directory = std::env::temp_dir().join(format!("g0-ir-burn-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    let graph = captured
        .with_weight_package(&directory, "mlp.girw")
        .unwrap();
    assert!(directory.join("mlp.girw").exists());
    assert!(!directory.join(".mlp.girw.partial").exists());
    let external = graph
        .values
        .iter()
        .filter(|v| matches!(v.data, Some(g0_ir::TensorData::External(_))))
        .count();
    assert_eq!(external, 3);
    let resolver = FileWeightResolver::new(&directory);
    let executor = ReferenceExecutor::new_with_resolver(graph, resolver).unwrap();
    let packaged = executor
        .execute_typed_outputs(&[("x", TensorValue::F32(x.clone()))])
        .unwrap();
    let inline = reference(&captured.graph, &[("x", TensorValue::F32(x))]);
    assert_eq!(packaged, inline);
    std::fs::remove_dir_all(&directory).unwrap();
}

// verifies: REQ-BURN-002
#[test]
fn running_statistics_stay_with_the_caller_even_after_a_panic() {
    let mut model = Cnn::new(&cpu());
    model.norm = trained_norm(model.norm);
    let image = || Input::float32("image", [1, 1, 8, 8], values(64, 14));
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        capture("cnn", &model, vec![image()], |model, ports| {
            let image = ports.float::<4>("image")?;
            ports.output_float("logits", model.forward(image).reshape([7, 7]))
        })
    }));
    assert!(panicked.is_err());
    let devices = model.devices();
    assert!(devices.iter().all(|d| *d == cpu()), "{devices:?}");
    let x = Tensor::<4>::from_data(TensorData::new(values(64, 14), [1, 1, 8, 8]), &cpu());
    model.forward(x);
}
