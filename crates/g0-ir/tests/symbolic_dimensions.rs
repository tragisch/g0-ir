//! Symbolic dimensions: a JSON template declares `dimensions`, and
//! `from_json_with_dimensions` (CLI `--dim`) binds them before reading.

use std::collections::BTreeMap;

use g0_ir::serialization::json;
use g0_ir::{JsonError, ReferenceExecutor, TensorValue};

/// `x: [N, 4]` → `Reshape` to `[N, 2, 2]` → `Relu`; the reshape target is an
/// integer-array attribute that names `N` as well.
const TEMPLATE: &str = r#"{"format_version":4,"opset_version":1,"name":"template","dimensions":["N"],"metadata":{},"inputs":[0],"outputs":[2],
"values":[
 {"id":0,"name":"x","producer":0,"tensor":{"dtype":"float32","shape":["N",4],"layout":null,"quantization":null,"name":"x"},"data":null},
 {"id":1,"name":"r","producer":1,"tensor":{"dtype":"float32","shape":["N",2,2],"layout":null,"quantization":null,"name":"r"},"data":null},
 {"id":2,"name":"y","producer":2,"tensor":{"dtype":"float32","shape":["N",2,2],"layout":null,"quantization":null,"name":"y"},"data":null}],
"nodes":[
 {"id":0,"name":"x","operation":"Input","inputs":[],"outputs":[0],"attributes":{},"metadata":{}},
 {"id":1,"name":"r","operation":"Reshape","inputs":[0],"outputs":[1],"attributes":{"shape":["N",2,2]},"metadata":{}},
 {"id":2,"name":"y","operation":"ReLU","inputs":[1],"outputs":[2],"attributes":{},"metadata":{}}]}"#;

fn dims(entries: &[(&str, usize)]) -> BTreeMap<String, usize> {
    entries
        .iter()
        .map(|(name, size)| (name.to_string(), *size))
        .collect()
}

fn schema_message(result: Result<g0_ir::Graph, JsonError>) -> String {
    match result {
        Err(JsonError::Schema(message)) => message,
        other => panic!("expected a schema error, got {other:?}"),
    }
}

// clarifies: REQ-JSON-006
#[test]
fn declared_dimensions_lists_the_template_symbols() {
    assert_eq!(json::declared_dimensions(TEMPLATE).unwrap(), vec!["N"]);
    let concrete = TEMPLATE.replace(r#""dimensions":["N"],"#, "");
    assert!(json::declared_dimensions(&concrete).unwrap().is_empty());
}

// verifies: REQ-JSON-006
// verifies: REQ-DYN-005
#[test]
fn specialization_binds_shapes_and_attributes() {
    for size in [1, 3] {
        let graph = json::from_json_with_dimensions(TEMPLATE, &dims(&[("N", size)])).unwrap();
        graph.validate().unwrap();
        assert_eq!(graph.values[0].tensor.shape, vec![size, 4]);
        assert_eq!(graph.values[2].tensor.shape, vec![size, 2, 2]);
        let input = (0..size * 4)
            .map(|index| index as f32 - 2.0)
            .collect::<Vec<_>>();
        let output = ReferenceExecutor::new(graph)
            .unwrap()
            .execute_positional(&[&input])
            .unwrap();
        let expected = input.iter().map(|value| value.max(0.0)).collect::<Vec<_>>();
        assert_eq!(output, expected);
    }
}

// verifies: REQ-JSON-006
#[test]
fn specialized_graph_is_an_ordinary_concrete_document() {
    let graph = json::from_json_with_dimensions(TEMPLATE, &dims(&[("N", 2)])).unwrap();
    let written = json::to_json(&graph);
    assert!(!written.contains("dimensions"));
    assert_eq!(json::from_json(&written).unwrap(), graph);
}

// verifies: REQ-JSON-006
#[test]
fn unbound_and_undeclared_dimensions_are_rejected() {
    let message = schema_message(json::from_json(TEMPLATE));
    assert!(
        message.contains("`N`") && message.contains("--dim"),
        "{message}"
    );

    let message = schema_message(json::from_json_with_dimensions(
        TEMPLATE,
        &dims(&[("N", 2), ("M", 3)]),
    ));
    assert!(message.contains("`M` is not declared"), "{message}");

    let stray = TEMPLATE.replacen(r#""shape":["N",4]"#, r#""shape":["B",4]"#, 1);
    let message = schema_message(json::from_json_with_dimensions(&stray, &dims(&[("N", 2)])));
    assert!(message.contains("`B` in tensor.shape"), "{message}");
}

// verifies: REQ-JSON-006
#[test]
fn dimension_names_must_be_identifiers_and_unique() {
    for declaration in [r#"["N","N"]"#, r#"["2N"]"#, r#"["n-1"]"#, r#"[""]"#] {
        let document = TEMPLATE.replace(r#"["N"],"#, &format!("{declaration},"));
        assert!(
            matches!(
                json::declared_dimensions(&document),
                Err(JsonError::Schema(_))
            ),
            "{declaration} should be rejected"
        );
    }
}

// verifies: REQ-JSON-006
#[test]
fn symbols_bind_inline_int64_constant_values() {
    // `Expand` to a shape held in an attribute and an int64 constant naming N.
    let document = r#"{"format_version":4,"opset_version":2,"name":"t","dimensions":["N"],"metadata":{},"inputs":[],"outputs":[0],
"values":[{"id":0,"name":"c","producer":0,"tensor":{"dtype":"int64","shape":[2],"layout":null,"quantization":null,"name":"c"},"data":{"kind":"inline","storage_dtype":"int64","values":["N",7]}}],
"nodes":[{"id":0,"name":"c","operation":"Constant","inputs":[],"outputs":[0],"attributes":{},"metadata":{}}]}"#;
    let graph = json::from_json_with_dimensions(document, &dims(&[("N", 5)])).unwrap();
    graph.validate().unwrap();
    let output = ReferenceExecutor::new(graph)
        .unwrap()
        .execute_typed_outputs_positional(&[])
        .unwrap();
    assert_eq!(output, vec![TensorValue::I64(vec![5, 7])]);
}

// verifies: REQ-JSON-014
#[test]
fn cli_binds_dimensions_with_dim() {
    let load = |_: &str| Ok(TEMPLATE.to_string());
    let args = |extra: &[&str]| {
        ["check", "template.json"]
            .iter()
            .chain(extra)
            .map(|arg| arg.to_string())
            .collect::<Vec<_>>()
    };
    let error = g0_ir::cli::run_with_loader(&args(&[]), load).unwrap_err();
    assert!(error.contains("`N`"), "{error}");
    assert_eq!(
        g0_ir::cli::run_with_loader(&args(&["--dim", "N=4"]), load).unwrap(),
        "ok\n"
    );
    let concrete = g0_ir::cli::run_with_loader(
        &["json", "template.json", "--dim", "N=4"].map(String::from),
        load,
    )
    .unwrap();
    let graph = json::from_json_with_dimensions(TEMPLATE, &dims(&[("N", 4)])).unwrap();
    assert_eq!(concrete.trim_end(), json::to_json(&graph));
    for extra in [
        ["--dim", "N=4", "--dim", "M=2"],
        ["--dim", "N=4", "--dim", "N=2"],
    ] {
        assert!(g0_ir::cli::run_with_loader(&args(&extra), load).is_err());
    }
    let error = g0_ir::cli::run_with_loader(&args(&["--dim", "N=-1"]), load).unwrap_err();
    assert!(error.contains("<name>=<size>"), "{error}");
}

// verifies: REQ-JSON-006
// verifies: REQ-JSON-013
#[test]
fn dimension_expressions_combine_names_and_integers() {
    // `x: [N, 4]` → `Reshape` to `[N*4]`, written as an expression.
    let flat = TEMPLATE
        .replace(r#""shape":["N",2,2]"#, r#""shape":["N*4"]"#)
        .replace(
            r#""attributes":{"shape":["N",2,2]}"#,
            r#""attributes":{"shape":["4 * N"]}"#,
        );
    let graph = json::from_json_with_dimensions(&flat, &dims(&[("N", 3)])).unwrap();
    graph.validate().unwrap();
    assert_eq!(graph.values[2].tensor.shape, vec![12]);

    let document = r#"{"format_version":4,"opset_version":2,"name":"t","dimensions":["B","T"],"metadata":{},"inputs":[],"outputs":[0],
"values":[{"id":0,"name":"c","producer":0,"tensor":{"dtype":"int64","shape":["B*T-B*2+1"],"layout":null,"quantization":null,"name":"c"},"data":{"kind":"inline","storage_dtype":"int64","values":["T-B*T",1,2,3,4,5,6]}}],
"nodes":[{"id":0,"name":"c","operation":"Constant","inputs":[],"outputs":[0],"attributes":{},"metadata":{}}]}"#;
    let graph = json::from_json_with_dimensions(document, &dims(&[("B", 2), ("T", 5)])).unwrap();
    assert_eq!(graph.values[0].tensor.shape, vec![7]);
    assert_eq!(
        graph.values[0].data,
        Some(g0_ir::graph::TensorData::Int64(vec![-5, 1, 2, 3, 4, 5, 6]))
    );

    for bad in ["N*", "N**2", "(N)", "N/2", "-N", "N+M", "1 2"] {
        let document =
            TEMPLATE.replacen(r#""shape":["N",4]"#, &format!(r#""shape":["{bad}",4]"#), 1);
        assert!(
            matches!(
                json::from_json_with_dimensions(&document, &dims(&[("N", 2)])),
                Err(JsonError::Schema(_))
            ),
            "{bad} should be rejected"
        );
    }
    let negative = TEMPLATE.replacen(r#""shape":["N",4]"#, r#""shape":["N-3",4]"#, 1);
    let message = schema_message(json::from_json_with_dimensions(
        &negative,
        &dims(&[("N", 2)]),
    ));
    assert!(message.contains("negative"), "{message}");
}

// verifies: REQ-JSON-013
#[test]
fn template_version_and_checked_arithmetic() {
    let bindings = dims(&[("N", 2)]);
    for version in 1..=3 {
        let old = TEMPLATE.replace(
            r#""format_version":4"#,
            &format!(r#""format_version":{version}"#),
        );
        assert!(
            schema_message(json::from_json_with_dimensions(&old, &bindings))
                .contains("format_version")
        );
    }
    for expression in [
        "9223372036854775808",
        "9223372036854775807+N",
        "N*4611686018427387904",
        "0-9223372036854775807-N",
    ] {
        let doc = TEMPLATE.replacen(
            r#""shape":["N",4]"#,
            &format!(r#""shape":["{expression}",4]"#),
            1,
        );
        assert!(
            schema_message(json::from_json_with_dimensions(&doc, &bindings)).contains("overflows")
        );
    }
}
