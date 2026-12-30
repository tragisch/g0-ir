//! Parameter identity, weight bytes, packages and capture boundaries.

use burn::module::{Lora, Module, Param};
use burn::nn::{Linear, LinearConfig, Relu};
use burn::prelude::*;
use g0_ir::{FileWeightResolver, ReferenceExecutor, TensorData as GraphData, TensorValue};
use g0_ir_burn::{BurnError, Captured, Input, capture};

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

#[derive(Module, Debug)]
struct Inner {
    projection: Linear,
}

#[derive(Module, Debug)]
struct Tied {
    encoder: Inner,
    decoder: Linear,
    head: Linear,
}

impl Tied {
    fn new(device: &Device) -> Self {
        let projection = LinearConfig::new(4, 4).init(device);
        Self {
            // The decoder is the same layer as the encoder projection.
            decoder: projection.clone(),
            encoder: Inner { projection },
            head: LinearConfig::new(4, 2).with_bias(false).init(device),
        }
    }

    fn forward(&self, x: Tensor<2>) -> Tensor<2> {
        let x = self.encoder.projection.forward(x);
        let x = self.decoder.forward(Relu::new().forward(x));
        self.head.forward(x)
    }
}

fn capture_tied(model: &Tied, batch: usize) -> Result<Captured, BurnError> {
    capture(
        "tied",
        model,
        vec![Input::float32("x", [batch, 4], values(batch * 4, 1))],
        |model, ports| {
            let x = ports.float::<2>("x")?;
            ports.output_float("y", model.forward(x))
        },
    )
}

fn bytes(values: &[f32]) -> Vec<u8> {
    values.iter().flat_map(|v| v.to_le_bytes()).collect()
}

fn inline(captured: &Captured, path: &str) -> Vec<f32> {
    let entry = captured
        .report
        .parameters
        .iter()
        .find(|p| p.paths[0] == path)
        .unwrap_or_else(|| panic!("{path} missing"));
    match &captured.graph.values[entry.value.unwrap().0].data {
        Some(GraphData::Float32(data)) => data.clone(),
        other => panic!("{path}: {other:?}"),
    }
}

// verifies: REQ-BURN-004
#[test]
fn parameters_shared_between_module_paths_are_stored_once() {
    let model = Tied::new(&Device::flex());
    let captured = capture_tied(&model, 2).unwrap();
    let report = &captured.report;
    let shared = &report.parameters[0];
    assert_eq!(
        shared.paths,
        ["encoder.projection.weight", "decoder.weight"]
    );
    assert_eq!(
        report.parameters[1].paths,
        ["encoder.projection.bias", "decoder.bias"]
    );
    assert_eq!(report.parameters[2].paths, ["head.weight"]);
    assert_eq!(report.parameters.len(), 3);
    let stored = captured
        .graph
        .values
        .iter()
        .filter(|v| matches!(v.data, Some(GraphData::Float32(ref d)) if d.len() == 16))
        .count();
    assert_eq!(stored, 1, "one 4x4 weight tensor");
    let text = report.to_text();
    assert!(
        text.contains("parameter encoder.projection.weight,decoder.weight "),
        "{text}"
    );
    // Constants that are not parameters carry names no module path can have.
    for constant in &report.constants {
        assert!(constant.name.contains(':'), "{}", constant.name);
    }
}

// verifies: REQ-BURN-004
#[test]
fn a_reparameterized_parameter_is_rejected_by_path() {
    let model = Tied::new(&Device::flex()).apply_lora(Lora::new(2, 4.0));
    let error = capture_tied(&model, 2).unwrap_err();
    let BurnError::UnmatchedParameter { path, reason } = &error else {
        panic!("unexpected error {error}");
    };
    assert!(path.ends_with(".weight"), "{path}");
    assert!(reason.contains("reparameterization"), "{reason}");
}

// verifies: REQ-BURN-005
#[test]
fn trained_bytes_reach_inline_constants_and_packages_unchanged() {
    let model = Tied::new(&Device::flex());
    let captured = capture_tied(&model, 2).unwrap();
    let weight = model
        .head
        .weight
        .val()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(bytes(&inline(&captured, "head.weight")), bytes(&weight));
    let bias = model
        .decoder
        .bias
        .as_ref()
        .unwrap()
        .val()
        .into_data()
        .try_to_vec::<f32>()
        .unwrap();
    assert_eq!(
        bytes(&inline(&captured, "encoder.projection.bias")),
        bytes(&bias)
    );

    let root = std::env::temp_dir().join(format!("g0-ir-burn-bytes-{}", std::process::id()));
    let (first, second) = (root.join("first"), root.join("second"));
    std::fs::create_dir_all(&first).unwrap();
    std::fs::create_dir_all(&second).unwrap();
    let graph = captured.with_weight_package(&first, "tied.girw").unwrap();
    captured.with_weight_package(&second, "tied.girw").unwrap();
    let package = std::fs::read(first.join("tied.girw")).unwrap();
    assert_eq!(
        package,
        std::fs::read(second.join("tied.girw")).unwrap(),
        "repeatable package"
    );
    let info = g0_ir::inspect_package(first.join("tied.girw")).unwrap();
    let entry = info
        .entries
        .iter()
        .find(|e| e.name == "head.weight")
        .unwrap();
    let start = entry.offset as usize;
    assert_eq!(
        &package[start..start + entry.byte_length as usize],
        bytes(&weight).as_slice()
    );
    let names: Vec<_> = info.entries.iter().map(|e| e.name.as_str()).collect();
    assert_eq!(names.len(), 3, "{names:?}");

    let x = values(8, 1);
    let packaged = ReferenceExecutor::new_with_resolver(graph, FileWeightResolver::new(&first))
        .unwrap()
        .execute_typed_outputs(&[("x", TensorValue::F32(x.clone()))])
        .unwrap();
    let direct = ReferenceExecutor::new(captured.graph.clone())
        .unwrap()
        .execute_typed_outputs(&[("x", TensorValue::F32(x))])
        .unwrap();
    assert_eq!(packaged, direct);
    std::fs::remove_dir_all(&root).unwrap();
}

// verifies: REQ-BURN-005
#[test]
fn a_failed_export_leaves_no_package() {
    let model = Tied::new(&Device::flex());
    let captured = capture_tied(&model, 2).unwrap();
    let missing = std::env::temp_dir().join(format!("g0-ir-burn-missing-{}", std::process::id()));
    let error = captured
        .with_weight_package(&missing, "tied.girw")
        .unwrap_err();
    assert!(matches!(error, BurnError::Weights(_)), "{error}");
    assert!(!missing.exists());
}

// verifies: REQ-BURN-005
#[test]
fn unsupported_parameter_dtypes_are_rejected_by_path() {
    let mut model = Tied::new(&Device::flex());
    let double = Tensor::<2>::from_data(
        TensorData::new(vec![0.5f64; 8], [4, 2]),
        (&Device::flex(), burn::tensor::DType::F64),
    );
    assert_eq!(double.dtype(), burn::tensor::DType::F64);
    model.head.weight = Param::from_tensor(double);
    let error = capture(
        "double",
        &model,
        vec![Input::float32("x", [2, 4], values(8, 2))],
        |model, ports| {
            let x = ports.float::<2>("x")?;
            ports.output_float(
                "y",
                x.matmul(model.head.weight.val().cast(burn::tensor::DType::F32)),
            )
        },
    )
    .unwrap_err();
    assert!(
        matches!(&error, BurnError::UnsupportedDType { name, .. } if name == "head.weight"),
        "{error}"
    );
}

// verifies: REQ-BURN-002
#[test]
fn each_batch_size_is_a_separate_concrete_graph() {
    let model = Tied::new(&Device::flex());
    let two = capture_tied(&model, 2).unwrap();
    let three = capture_tied(&model, 3).unwrap();
    assert_eq!(
        two.graph.values[two.graph.inputs[0].0].tensor.shape,
        vec![2, 4]
    );
    assert_eq!(
        three.graph.values[three.graph.inputs[0].0].tensor.shape,
        vec![3, 4]
    );
    let wrong = ReferenceExecutor::new(two.graph)
        .unwrap()
        .execute_typed_outputs(&[("x", TensorValue::F32(values(12, 3)))]);
    assert!(
        wrong.is_err(),
        "a batch of three is rejected by the batch-two graph"
    );
}

// verifies: REQ-BURN-002
#[test]
fn a_failed_capture_leaves_the_next_capture_working() {
    let model = Tied::new(&Device::flex());
    let failed = capture(
        "tied",
        &model,
        vec![Input::float32("x", [2, 4], values(8, 4))],
        |_, ports| ports.float::<2>("missing").map(|_| ()),
    );
    assert!(failed.is_err());
    let first = capture_tied(&model, 2).unwrap().to_json();
    let panicked = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        capture(
            "tied",
            &model,
            vec![Input::float32("x", [2, 4], values(8, 4))],
            |_, ports| {
                let x = ports.float::<2>("x")?;
                ports.output_float("y", x.reshape([3, 3]))
            },
        )
    }));
    assert!(panicked.is_err(), "Burn rejects the reshape with a panic");
    let second = capture_tied(&model, 2).unwrap().to_json();
    assert_eq!(first, second);
    // The caller's model still runs on its own device.
    model.forward(Tensor::<2>::zeros([1, 4], &Device::flex()));
}
