//! One row of the published operation matrix per case: the Burn function is
//! run on Burn's flex CPU backend and, captured, by the G0-IR reference
//! executor. Rejected rows name the Burn operation and attribute.

use burn::nn::Relu;
use burn::nn::pool::{AvgPool2dConfig, MaxPool2dConfig};
use burn::prelude::*;
use burn::tensor::{Distribution, activation, s};
use g0_ir::{ReferenceExecutor, TensorValue};
use g0_ir_burn::{BurnError, Input, capture};

const SHAPE: [usize; 3] = [2, 3, 4];

fn values(seed: u32) -> Vec<f32> {
    let mut state = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
    (0..24)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 17;
            state ^= state << 5;
            (state % 2001) as f32 / 1000.0 - 1.0
        })
        .collect()
}

fn integers() -> Vec<i64> {
    (0..24).map(|i| (i * 7 % 5) - 2).collect()
}

type Row = fn(Tensor<3>, Tensor<3>, Tensor<3, Int>) -> Tensor<3>;

fn tensors(device: &Device) -> (Tensor<3>, Tensor<3>, Tensor<3, Int>) {
    (
        Tensor::from_data(TensorData::new(values(1), SHAPE), device),
        Tensor::from_data(TensorData::new(values(2), SHAPE), device),
        Tensor::from_data(TensorData::new(integers(), SHAPE), device),
    )
}

fn run(name: &str, row: Row) -> Result<(Vec<f32>, Vec<f32>), BurnError> {
    let cpu = Device::flex();
    let (a, b, k) = tensors(&cpu);
    let expected = row(a, b, k)
        .into_data()
        .convert::<f32>()
        .try_to_vec::<f32>()
        .unwrap();
    let captured = capture(
        name,
        &Relu::new(),
        vec![
            Input::float32("a", SHAPE, values(1)),
            Input::float32("b", SHAPE, values(2)),
            Input::int64("k", SHAPE, integers()),
        ],
        |_, ports| {
            let a = ports.float::<3>("a")?;
            let b = ports.float::<3>("b")?;
            let k = ports.int::<3>("k")?;
            ports.output_float("y", row(a, b, k))
        },
    )?;
    let actual = ReferenceExecutor::new(captured.graph)
        .unwrap_or_else(|e| panic!("{name}: {e}"))
        .execute_typed_outputs(&[
            ("a", TensorValue::F32(values(1))),
            ("b", TensorValue::F32(values(2))),
            ("k", TensorValue::I64(integers())),
        ])
        .unwrap_or_else(|e| panic!("{name}: {e}"));
    let TensorValue::F32(actual) = &actual[0] else {
        panic!("{name}: output is not float32");
    };
    Ok((expected, actual.clone()))
}

fn check(name: &str, row: Row, tolerance: f32) {
    let (expected, actual) = run(name, row).unwrap_or_else(|e| panic!("{name}: {e}"));
    assert_eq!(expected.len(), actual.len(), "{name}: length");
    for (i, (x, y)) in expected.iter().zip(&actual).enumerate() {
        assert!(
            (x - y).abs() <= tolerance * (1.0 + x.abs()) || (x.is_nan() && y.is_nan()),
            "{name}[{i}]: Burn {x}, G0-IR {y}"
        );
    }
}

fn reject(name: &str, row: Row, operation: &str, detail: &str) {
    let error = run(name, row).expect_err(name);
    let text = error.to_string();
    assert!(
        text.contains(&format!("Burn operation {operation} at position ")),
        "{name}: {text}"
    );
    assert!(text.contains(detail), "{name}: {text}");
}

// clarifies: REQ-BURN-003
#[test]
fn elementwise_rows_match_burn() {
    let rows: &[(&str, Row)] = &[
        ("add", |a, b, _| a + b),
        ("add broadcast", |a, b, _| a + b.slice([0..1, 0..3, 0..1])),
        ("add scalar", |a, _, _| a + 0.5),
        ("sub", |a, b, _| a - b),
        ("sub scalar", |a, _, _| a - 2.0),
        ("mul", |a, b, _| a * b),
        ("mul scalar", |a, _, _| a * -3.0),
        ("div", |a, b, _| a / (b.abs() + 0.5)),
        ("div scalar", |a, _, _| a / 4.0),
        ("neg", |a, _, _| -a),
        ("abs", |a, _, _| a.abs()),
        ("exp", |a, _, _| a.exp()),
        ("log", |a, _, _| (a.abs() + 0.1).log()),
        ("sqrt", |a, _, _| a.abs().sqrt()),
        ("erf", |a, _, _| a.erf()),
        ("sin", |a, _, _| a.sin()),
        ("cos", |a, _, _| a.cos()),
        ("tanh", |a, _, _| a.tanh()),
        ("recip", |a, _, _| (a.abs() + 0.5).recip()),
        ("powf scalar", |a, _, _| a.abs().powf_scalar(1.5)),
        ("powi scalar", |a, _, _| a.powi_scalar(3)),
        ("clamp", |a, _, _| a.clamp(-0.25, 0.5)),
        ("clamp min", |a, _, _| a.clamp_min(0.1)),
        ("clamp max", |a, _, _| a.clamp_max(-0.1)),
        ("relu", |a, _, _| activation::relu(a)),
        ("gelu", |a, _, _| activation::gelu(a)),
        ("sigmoid", |a, _, _| activation::sigmoid(a)),
        ("softmax last axis", |a, _, _| activation::softmax(a, 2)),
        ("softmax first axis", |a, _, _| activation::softmax(a, 0)),
    ];
    for (name, row) in rows {
        check(name, *row, 1e-5);
    }
}

// clarifies: REQ-BURN-003
#[test]
fn shape_rows_match_burn() {
    let rows: &[(&str, Row)] = &[
        ("matmul", |a, b, _| a.matmul(b.swap_dims(1, 2))),
        ("matmul broadcast", |a, b, _| {
            a.matmul(b.slice([0..1, 0..3, 0..4]).swap_dims(1, 2))
        }),
        ("reshape", |a, _, _| a.reshape([4, 3, 2])),
        ("reshape inferred", |a, _, _| a.reshape([0, -1, 2])),
        ("swap dims", |a, _, _| a.swap_dims(0, 2)),
        ("permute", |a, _, _| a.permute([2, 0, 1])),
        ("permute negative", |a, _, _| a.permute([-1, 0, 1])),
        ("expand", |a, _, _| {
            a.slice([0..2, 0..1, 0..4]).expand([2, 3, 4])
        }),
        ("slice", |a, _, _| a.slice([0..2, 1..3, 1..4])),
        ("slice negative", |a, _, _| a.slice(s![.., -2.., ..-1])),
        ("slice step", |a, _, _| a.slice(s![.., .., 0..4;2])),
        ("cat", |a, b, _| Tensor::cat(vec![a, b], 1)),
        ("select", |a, _, _| {
            let device = a.device();
            a.select(2, Tensor::<1, Int>::from_data([3i64, 0, 3], &device))
        }),
        ("mask where", |a, b, _| {
            let mask = a.clone().greater(b.clone());
            a.mask_where(mask, b)
        }),
        ("mask fill", |a, b, _| a.mask_fill(b.lower_elem(0.0), 9.0)),
        ("pad constant", |a, _, _| {
            a.pad([(0, 1), (2, 0)], burn::tensor::ops::PadMode::Constant(0.5))
        }),
        ("zeros", |a, _, _| {
            a.clone() + Tensor::zeros(SHAPE, &a.device())
        }),
        ("ones", |a, _, _| {
            a.clone() * Tensor::ones(SHAPE, &a.device())
        }),
        ("full", |a, _, _| {
            a.clone() - Tensor::full(SHAPE, 0.25, &a.device())
        }),
        ("constant data", |a, _, _| {
            let device = a.device();
            a * Tensor::<1>::from_data([1.0, -1.0, 2.0, 0.5], &device).reshape([1, 1, 4])
        }),
    ];
    for (name, row) in rows {
        check(name, *row, 1e-5);
    }
}

// clarifies: REQ-BURN-003
#[test]
fn reduction_rows_match_burn() {
    let rows: &[(&str, Row)] = &[
        ("mean dim", |a, _, _| a.mean_dim(2)),
        ("sum dim", |a, _, _| a.sum_dim(1)),
        ("max dim", |a, _, _| a.max_dim(0)),
        ("min dim", |a, _, _| a.min_dim(2)),
        ("mean", |a, _, _| a.mean().reshape([1, 1, 1])),
        ("sum", |a, _, _| a.sum().reshape([1, 1, 1])),
        ("max", |a, _, _| a.max().reshape([1, 1, 1])),
        ("min", |a, _, _| a.min().reshape([1, 1, 1])),
        ("argmax", |a, _, _| a.argmax(2).float()),
    ];
    for (name, row) in rows {
        check(name, *row, 1e-5);
    }
}

// clarifies: REQ-BURN-003
#[test]
fn comparison_boolean_and_integer_rows_are_exact() {
    let rows: &[(&str, Row)] = &[
        ("equal", |a, b, _| {
            a.clone()
                .equal(a.clone().mask_where(b.greater_elem(0.0), a.neg()))
                .float()
        }),
        ("equal elem", |_, _, k| k.equal_elem(1).float()),
        ("not equal", |a, b, _| a.not_equal(b).float()),
        ("not equal elem", |_, _, k| k.not_equal_elem(0).float()),
        ("greater", |a, b, _| a.greater(b).float()),
        ("greater elem", |a, _, _| a.greater_elem(0.1).float()),
        ("greater equal", |a, b, _| a.greater_equal(b).float()),
        ("greater equal elem", |_, _, k| {
            k.greater_equal_elem(1).float()
        }),
        ("lower", |a, b, _| a.lower(b).float()),
        ("lower elem", |a, _, _| a.lower_elem(-0.1).float()),
        ("lower equal", |a, b, _| a.lower_equal(b).float()),
        ("lower equal elem", |_, _, k| k.lower_equal_elem(-1).float()),
        ("and", |a, b, _| {
            a.clone()
                .greater_elem(0.0)
                .bool_and(b.greater_elem(0.0))
                .float()
        }),
        ("or", |a, b, _| {
            a.greater_elem(0.5).bool_or(b.lower_elem(-0.5)).float()
        }),
        ("not", |a, _, _| a.greater_elem(0.0).bool_not().float()),
        ("bool to int", |a, _, _| a.greater_elem(0.0).int().float()),
        ("int add", |_, _, k| (k.clone() + k + 3).float()),
        ("int sub mul", |_, _, k| ((k.clone() - 1) * k).float()),
        ("int neg abs", |_, _, k| (-k).abs().float()),
        ("float to int", |a, _, _| (a * 3.0).int().float()),
        ("int compare", |_, _, k| k.clone().greater(k.neg()).float()),
    ];
    for (name, row) in rows {
        check(name, *row, 0.0);
    }
}

// clarifies: REQ-BURN-003
#[test]
fn module_function_rows_match_burn() {
    let rows: &[(&str, Row)] = &[
        ("max pool", |a, _, _| {
            let pool = MaxPool2dConfig::new([2, 2]).with_strides([1, 1]).init();
            pool.forward(a.reshape([2, 1, 3, 4])).reshape([2, 2, 3])
        }),
        ("max pool padded", |a, _, _| {
            let pool = MaxPool2dConfig::new([3, 3])
                .with_strides([2, 2])
                .with_padding(burn::nn::PaddingConfig2d::Explicit(1, 1, 1, 1))
                .init();
            pool.forward(a.reshape([2, 1, 3, 4])).reshape([2, 2, 2])
        }),
        ("average pool counting padding", |a, _, _| {
            let pool = AvgPool2dConfig::new([3, 3])
                .with_strides([1, 1])
                .with_padding(burn::nn::PaddingConfig2d::Explicit(1, 1, 1, 1))
                .with_count_include_pad(true)
                .init();
            pool.forward(a.reshape([2, 1, 3, 4])).reshape([2, 3, 4])
        }),
        ("layer norm without bias", |a, _, _| {
            let device = a.device();
            burn::tensor::module::layer_norm(
                a,
                Tensor::<1>::from_data([1.0, 2.0, 0.5, -1.0], &device),
                None,
                1e-5,
            )
        }),
    ];
    for (name, row) in rows {
        check(name, *row, 1e-5);
    }
}

// clarifies: REQ-BURN-003
#[test]
fn operations_outside_the_profile_are_rejected() {
    reject(
        "leaky relu",
        |a, _, _| activation::leaky_relu(a, 0.1),
        "Activation.LeakyRelu",
        "LeakyRelu",
    );
    reject(
        "log softmax",
        |a, _, _| activation::log_softmax(a, 2),
        "Activation.LogSoftmax",
        "LogSoftmax",
    );
    reject(
        "cumsum",
        |a, _, _| a.cumsum(2),
        "NumericFloat.CumSum",
        "CumSum",
    );
    reject(
        "random",
        |a, _, _| a.random_like(Distribution::Default),
        "Float.Random",
        "Random",
    );
    reject(
        "slice assign",
        |a, b, _| a.slice_assign([0..2, 0..1, 0..4], b.slice([0..2, 0..1, 0..4])),
        "BaseFloat.SliceAssign",
        "SliceAssign",
    );
    reject(
        "gather",
        |a, _, k| a.gather(2, k.abs()),
        "BaseFloat.Gather",
        "Gather",
    );
    reject(
        "int sum",
        |_, _, k| k.sum_dim(2).float(),
        "NumericInt.SumDim",
        "for integer tensors",
    );
    reject(
        "int argmax",
        |_, _, k| k.argmax(2).float(),
        "NumericInt.ArgMax",
        "for integer tensors",
    );
    reject(
        "reflect padding",
        |a, _, _| a.pad([(1, 1)], burn::tensor::ops::PadMode::Reflect),
        "NumericFloat.Pad",
        "mode = Reflect",
    );
    reject(
        "edge padding",
        |a, _, _| a.pad([(1, 1)], burn::tensor::ops::PadMode::Edge),
        "NumericFloat.Pad",
        "mode = Edge",
    );
    reject(
        "dilated pooling",
        |a, _, _| {
            let pool = MaxPool2dConfig::new([2, 2]).with_dilation([2, 1]).init();
            pool.forward(a.reshape([2, 1, 3, 4])).reshape([2, 1, -1])
        },
        "Module.MaxPool2d",
        "dilation = [2, 1]",
    );
    reject(
        "ceil average pooling",
        |a, _, _| {
            let pool = AvgPool2dConfig::new([2, 2]).with_ceil_mode(true).init();
            pool.forward(a.reshape([2, 1, 3, 4])).reshape([2, 1, -1])
        },
        "Module.AvgPool2d",
        "ceil_mode = true",
    );
}

// clarifies: REQ-BURN-003
#[test]
fn reduced_precision_and_quantized_dtypes_are_rejected() {
    let error = capture(
        "half",
        &Relu::new(),
        vec![Input::new(
            "h",
            TensorData::new(vec![burn::tensor::f16::from_f32(1.0); 2], [2]),
        )],
        |_, ports| {
            let h = ports.float::<1>("h")?;
            ports.output_float("y", h)
        },
    )
    .unwrap_err();
    assert!(
        matches!(&error, BurnError::UnsupportedDType { name, .. } if name == "h"),
        "{error}"
    );
}
