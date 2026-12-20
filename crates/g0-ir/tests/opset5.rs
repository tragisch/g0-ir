//! Opset 5: `Abs`, `Sin`, `Cos`, `Pow`, `Min`, `Max`, `Clip`, `ReduceMin`,
//! and `ArgMax` across builders, validation, JSON, the reference executor,
//! and the generated Rust.

mod support;

use std::collections::BTreeMap;
use std::fs;
use std::process::Command;

use g0_ir::backends::rust;
use g0_ir::graph::AttributeValue;
use g0_ir::serialization::json;
use g0_ir::{DType, Graph, Operation, ReferenceExecutor, TensorType, TensorValue, ValidationError};

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn run(graph: &Graph, inputs: &[TensorValue]) -> TensorValue {
    ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(inputs)
        .unwrap()
}

fn floats(value: TensorValue) -> Vec<f32> {
    match value {
        TensorValue::F32(values) => values,
        other => panic!("expected f32 output, got {other:?}"),
    }
}

/// Compiles the emitted Rust (unoptimized and optimized) and returns the
/// printed results of `call`.
fn emitted_outputs(graph: &Graph, label: &str, call: &str) -> Vec<String> {
    let mut outputs = Vec::new();
    for (variant, code) in [
        ("unoptimized", rust::emit_unoptimized(graph).unwrap()),
        ("optimized", rust::emit(graph).unwrap()),
    ] {
        let directory = std::env::temp_dir().join(format!(
            "g0_ir_opset5_{label}_{variant}_{}",
            std::process::id()
        ));
        fs::create_dir_all(&directory).unwrap();
        let source = directory.join("generated.rs");
        let binary = directory.join("generated");
        fs::write(
            &source,
            format!("{code}\nfn main() {{\n    println!(\"{{:?}}\", {call});\n}}\n"),
        )
        .unwrap();
        let compile = support::rustc()
            .args([
                source.as_os_str(),
                "--edition=2021".as_ref(),
                "-o".as_ref(),
                binary.as_os_str(),
            ])
            .output()
            .unwrap();
        assert!(
            compile.status.success(),
            "{label}/{variant}: generated Rust did not compile: {}",
            String::from_utf8_lossy(&compile.stderr)
        );
        let output = Command::new(&binary).output().unwrap();
        assert!(
            output.status.success(),
            "{label}/{variant}: generated Rust failed"
        );
        let _ = fs::remove_dir_all(&directory);
        outputs.push(String::from_utf8(output.stdout).unwrap().trim().to_string());
    }
    outputs
}

// clarifies: REQ-JSON-010
#[test]
fn opset5_operations_raise_the_opset_and_are_named() {
    for (operation, name) in [
        (Operation::Abs, "Abs"),
        (Operation::Sin, "Sin"),
        (Operation::Cos, "Cos"),
        (Operation::Pow, "Pow"),
        (Operation::Min, "Min"),
        (Operation::Max, "Max"),
        (Operation::Clip, "Clip"),
        (Operation::ReduceMin, "ReduceMin"),
        (Operation::ArgMax, "ArgMax"),
    ] {
        assert_eq!(operation.minimum_opset_version(), 5);
        assert_eq!(operation.as_str(), name);
        assert_eq!(Operation::from_str(name), Some(operation.clone()));
        assert!(Operation::ALL.contains(&operation));
    }

    let mut graph = Graph::new("abs");
    let x = graph.input("x", f32_tensor(&[2])).unwrap();
    assert_eq!(graph.opset_version, 1);
    let y = graph.abs("y", x).unwrap();
    graph.set_output(y).unwrap();
    assert_eq!(graph.opset_version, 5);
    graph.validate().unwrap();

    graph.opset_version = 4;
    assert!(matches!(
        graph.validate(),
        Err(ValidationError::InvalidAttribute { name, .. }) if name == "opset_version"
    ));
}

// clarifies: REQ-OPS-051
#[test]
fn unary_operations_match_std() {
    let mut graph = Graph::new("unary5");
    let x = graph.input("x", f32_tensor(&[5])).unwrap();
    let abs = graph.abs("abs", x).unwrap();
    let sin = graph.sin("sin", x).unwrap();
    let cos = graph.cos("cos", x).unwrap();
    let joined = graph.concat("joined", vec![abs, sin, cos], 0).unwrap();
    graph.set_output(joined).unwrap();
    graph.validate().unwrap();

    let input = [-2.5f32, -0.0, 0.5, 1.0, 3.0];
    let expected: Vec<f32> = input
        .iter()
        .map(|x| x.abs())
        .chain(input.iter().map(|x| x.sin()))
        .chain(input.iter().map(|x| x.cos()))
        .collect();
    let output = floats(run(&graph, &[TensorValue::F32(input.to_vec())]));
    assert_eq!(output, expected);

    for printed in emitted_outputs(&graph, "unary", &format!("run_unary5(&{input:?})")) {
        assert_eq!(printed, format!("{expected:?}"));
    }
}

// verifies: REQ-NUM-009
#[test]
fn binary_operations_broadcast_and_propagate_nan() {
    let mut graph = Graph::new("binary5");
    let left = graph.input("left", f32_tensor(&[2, 3])).unwrap();
    let right = graph.input("right", f32_tensor(&[3])).unwrap();
    let pow = graph.pow("pow", left, right).unwrap();
    let min = graph.min("min", left, right).unwrap();
    let max = graph.max("max", left, right).unwrap();
    let joined = graph.concat("joined", vec![pow, min, max], 0).unwrap();
    graph.set_output(joined).unwrap();
    graph.validate().unwrap();
    assert_eq!(graph.tensor(joined).unwrap().shape, vec![6, 3]);

    let input = vec![3.0f32, 4.0, 1.0, -2.0, 9.0, -1.0];
    let output = floats(run(
        &graph,
        &[
            TensorValue::F32(input),
            TensorValue::F32(vec![2.0, 0.5, f32::NAN]),
        ],
    ));
    let expected = [
        9.0,
        2.0,
        1.0,
        4.0,
        3.0,
        f32::NAN, // pow (1 ^ NaN is 1, as in IEEE 754)
        2.0,
        0.5,
        f32::NAN,
        -2.0,
        0.5,
        f32::NAN, // min
        3.0,
        4.0,
        f32::NAN,
        2.0,
        9.0,
        f32::NAN, // max
    ];
    assert_eq!(output.len(), expected.len());
    for (index, (actual, expected)) in output.iter().zip(expected).enumerate() {
        assert!(
            actual == &expected || actual.is_nan() && expected.is_nan(),
            "element {index}: {actual} != {expected}"
        );
    }

    for printed in emitted_outputs(
        &graph,
        "binary",
        "run_binary5(&[3.0, 4.0, 1.0, -2.0, 9.0, -1.0], &[2.0, 0.5, f32::NAN])",
    ) {
        assert_eq!(
            printed,
            "[9.0, 2.0, 1.0, 4.0, 3.0, NaN, 2.0, 0.5, NaN, -2.0, 0.5, NaN, 3.0, 4.0, NaN, 2.0, 9.0, NaN]"
        );
    }
}

// verifies: REQ-NUM-009
#[test]
fn clip_bounds_are_optional_and_checked() {
    let mut graph = Graph::new("clip5");
    let x = graph.input("x", f32_tensor(&[5])).unwrap();
    let both = graph.clip("both", x, Some(-1.0), Some(1.0)).unwrap();
    let lower = graph.clip("lower", x, Some(0.0), None).unwrap();
    let upper = graph.clip("upper", x, None, Some(f64::INFINITY)).unwrap();
    let joined = graph.concat("joined", vec![both, lower, upper], 0).unwrap();
    graph.set_output(joined).unwrap();
    graph.validate().unwrap();

    let input = vec![-3.0f32, -0.5, 0.25, 2.0, f32::NAN];
    let output = floats(run(&graph, &[TensorValue::F32(input)]));
    let expected = [
        -1.0,
        -0.5,
        0.25,
        1.0,
        f32::NAN,
        0.0,
        0.0,
        0.25,
        2.0,
        f32::NAN,
        -3.0,
        -0.5,
        0.25,
        2.0,
        f32::NAN,
    ];
    for (actual, expected) in output.iter().zip(expected) {
        assert!(actual == &expected || actual.is_nan() && expected.is_nan());
    }
    for printed in emitted_outputs(
        &graph,
        "clip",
        "run_clip5(&[-3.0, -0.5, 0.25, 2.0, f32::NAN])",
    ) {
        assert_eq!(
            printed,
            "[-1.0, -0.5, 0.25, 1.0, NaN, 0.0, 0.0, 0.25, 2.0, NaN, -3.0, -0.5, 0.25, 2.0, NaN]"
        );
    }

    let mut invalid = Graph::new("bad_clip");
    let x = invalid.input("x", f32_tensor(&[2])).unwrap();
    assert!(invalid.clip("c", x, Some(1.0), Some(0.0)).is_err());
    assert!(invalid.clip("c", x, Some(f64::NAN), None).is_err());

    // The validator applies the same rules to graphs from JSON.
    let y = invalid
        .operation(
            "c",
            Operation::Clip,
            [x],
            f32_tensor(&[2]),
            BTreeMap::from([
                ("min".to_string(), AttributeValue::Float(2.0)),
                ("max".to_string(), AttributeValue::Float(1.0)),
            ]),
        )
        .unwrap();
    invalid.set_output(y).unwrap();
    assert!(matches!(
        invalid.validate(),
        Err(ValidationError::InvalidAttribute { name, .. }) if name == "min"
    ));
}

// verifies: REQ-NUM-010
// verifies: REQ-RUST-006
#[test]
fn reduce_min_and_argmax() {
    let mut graph = Graph::new("reduce5");
    let x = graph.input("x", f32_tensor(&[2, 3])).unwrap();
    let min = graph.reduce_min("min", x, vec![1], false).unwrap();
    let all = graph.reduce_min("all", x, vec![0, 1], false).unwrap();
    let all = graph.reshape("all_flat", all, vec![1]).unwrap();
    let joined = graph.concat("joined", vec![min, all], 0).unwrap();
    graph.set_output(joined).unwrap();
    graph.validate().unwrap();
    let input = vec![3.0f32, -1.0, 2.0, 0.5, 7.0, 0.5];
    assert_eq!(
        floats(run(&graph, &[TensorValue::F32(input.clone())])),
        vec![-1.0, 0.5, -1.0]
    );
    for printed in emitted_outputs(&graph, "reduce_min", &format!("run_reduce5(&{input:?})")) {
        assert_eq!(printed, "[-1.0, 0.5, -1.0]");
    }

    let mut graph = Graph::new("argmax5");
    let x = graph.input("x", f32_tensor(&[2, 3])).unwrap();
    let rows = graph.argmax("rows", x, -1, false).unwrap();
    let columns = graph.argmax("columns", x, 0, true).unwrap();
    assert_eq!(graph.tensor(rows).unwrap().dtype, DType::Int64);
    assert_eq!(graph.tensor(columns).unwrap().shape, vec![1, 3]);
    let columns = graph.reshape("columns_flat", columns, vec![3]).unwrap();
    let joined = graph.concat("joined", vec![rows, columns], 0).unwrap();
    graph.set_output(joined).unwrap();
    graph.validate().unwrap();

    // Ties pick the first index; NaN counts as the maximum.
    let input = vec![1.0f32, 5.0, 5.0, f32::NAN, 0.0, 9.0];
    assert_eq!(
        run(&graph, &[TensorValue::F32(input)]),
        TensorValue::I64(vec![1, 0, 1, 0, 1])
    );
    for printed in emitted_outputs(
        &graph,
        "argmax",
        "run_argmax5(&[1.0, 5.0, 5.0, f32::NAN, 0.0, 9.0])",
    ) {
        assert_eq!(printed, "[1, 0, 1, 0, 1]");
    }

    let mut invalid = Graph::new("bad_argmax");
    let x = invalid.input("x", f32_tensor(&[2])).unwrap();
    assert!(invalid.argmax("a", x, 1, false).is_err());
    let y = invalid
        .operation(
            "a",
            Operation::ArgMax,
            [x],
            f32_tensor(&[]),
            BTreeMap::from([("axis".to_string(), AttributeValue::Int(0))]),
        )
        .unwrap();
    invalid.set_output(y).unwrap();
    assert!(matches!(
        invalid.validate(),
        Err(ValidationError::DTypeMismatch { .. })
    ));
}

// clarifies: REQ-JSON-010
#[test]
fn opset5_graphs_round_trip_through_json() {
    let mut graph = Graph::new("json5");
    let x = graph.input("x", f32_tensor(&[2, 3])).unwrap();
    let a = graph.abs("a", x).unwrap();
    let c = graph.clip("c", a, None, Some(2.0)).unwrap();
    let p = graph.pow("p", c, x).unwrap();
    let m = graph.max("m", p, x).unwrap();
    let r = graph.reduce_min("r", m, vec![0], true).unwrap();
    let i = graph.argmax("i", r, 1, false).unwrap();
    graph.set_output(i).unwrap();
    graph.validate().unwrap();

    let text = json::to_json(&graph);
    assert!(text.contains("\"opset_version\":5"));
    let parsed = json::from_json(&text).unwrap();
    assert_eq!(json::to_json(&parsed), text);
    parsed.validate().unwrap();

    let input = vec![1.5f32, -3.0, 0.5, 2.0, 1.0, -0.25];
    assert_eq!(
        run(&parsed, &[TensorValue::F32(input.clone())]),
        run(&graph, &[TensorValue::F32(input)])
    );
}

// clarifies: REQ-JSON-010
#[test]
fn opset5_needs_a_reader_that_knows_it() {
    let mut graph = Graph::new("sin_only");
    let x = graph.input("x", f32_tensor(&[1])).unwrap();
    let y = graph.sin("y", x).unwrap();
    graph.set_output(y).unwrap();
    let text = json::to_json(&graph).replace("\"opset_version\":5", "\"opset_version\":6");
    assert!(json::from_json(&text).is_err());
}
