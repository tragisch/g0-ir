use std::path::PathBuf;

use g0_ir::conformance::{self, Corpus};
use g0_ir::serialization::json;
use g0_ir::{Backend, Capabilities, DType, Graph, Operation, TensorType};
use g0_ir_cubecl::CubeClBackend;

fn corpus_path() -> PathBuf {
    let relative = "crates/g0-ir/tests/fixtures/conformance";
    if let Some(runfiles) = std::env::var_os("TEST_SRCDIR") {
        let paths: Vec<_> = std::fs::read_dir(runfiles)
            .unwrap()
            .map(|entry| entry.unwrap().path().join(relative))
            .filter(|path| path.join("manifest.json").is_file())
            .collect();
        assert_eq!(paths.len(), 1);
        paths.into_iter().next().unwrap()
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../..")
            .join(relative)
    }
}

// verifies: REQ-CUBECL-001
// verifies: REQ-CUBECL-008
#[test]
fn discovery_roundtrips_without_reading_stdin() {
    let profile = g0_ir::plugin::serve_with(&CubeClBackend, &["--capabilities".into()], || {
        panic!("capability query must not read stdin")
    })
    .unwrap();
    let parsed = Capabilities::from_profile_json(&profile).unwrap();
    assert_eq!(parsed, CubeClBackend.capabilities());
    assert_eq!(parsed.runtime_versions, [1, 2]);
    // Less, Where and bool only for the NaN-preserving ReLU of ONNX imports.
    assert_eq!(parsed.operations.len(), 16);
    for operation in [Operation::Less, Operation::Where] {
        assert!(parsed.operations.contains(&operation), "{operation:?}");
    }
    assert!(parsed.dtypes.contains(&DType::Bool));
}

fn envelope_path() -> PathBuf {
    corpus_path().join("../runtime-attention.json")
}

/// A runtime version 1 envelope around `graph` without symbols.
fn envelope(graph: &Graph) -> String {
    format!(
        r#"{{"runtime_version": 1, "dimensions": {{}}, "graph": {}}}"#,
        json::to_json(graph)
    )
}

fn ty(dtype: DType, shape: &[usize]) -> TensorType {
    TensorType::new(dtype, shape.to_vec())
}

// verifies: REQ-CUBECL-017
#[test]
fn plugin_emits_runtime_envelopes_unchanged() {
    let document = std::fs::read_to_string(envelope_path()).unwrap();
    assert!(document.contains(r#""d0""#));
    let output = g0_ir::plugin::serve_with(&CubeClBackend, &[], || Ok(document.clone())).unwrap();
    assert_eq!(output, document);
    let folder = std::env::temp_dir().join(format!("g0-cubecl-envelope-{}", std::process::id()));
    let args = [
        "--out".into(),
        folder.display().to_string(),
        "--".into(),
        "--bundle".into(),
    ];
    g0_ir::plugin::serve_with(&CubeClBackend, &args, || Ok(document.clone())).unwrap();
    assert_eq!(
        std::fs::read_to_string(folder.join("graph.json")).unwrap(),
        document
    );
    std::fs::remove_dir_all(folder).unwrap();
    // Backend arguments are checked as for concrete graphs.
    let args = ["--".into(), "--fast".into()];
    assert!(g0_ir::plugin::serve_with(&CubeClBackend, &args, || Ok(document.clone())).is_err());
}

// verifies: REQ-CUBECL-017
#[test]
fn plugin_rejects_unsupported_runtime_models_when_loaded() {
    let reject = |graph: &Graph, expected: &str| {
        let error =
            g0_ir::plugin::serve_with(&CubeClBackend, &[], || Ok(envelope(graph))).unwrap_err();
        assert!(error.contains(expected), "{expected}: {error}");
    };
    let mut g = Graph::new("operation");
    let x = g.input("x", ty(DType::Float32, &[2, 3])).unwrap();
    let y = g.sigmoid("y", x).unwrap();
    g.set_output(y).unwrap();
    reject(&g, "Sigmoid");
    let mut g = Graph::new("dtype");
    let x = g.input("x", ty(DType::Float64, &[2, 3])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    reject(&g, "float64");
    let mut g = Graph::new("rank");
    let x = g.input("x", ty(DType::Float32, &[1, 2, 1, 2, 3])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    reject(&g, "rank 5");
    let mut g = Graph::new("state");
    let x = g.input("x", ty(DType::Float32, &[2, 3])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    g.add_state(x, y).unwrap();
    reject(&g, "state");
    // Runtime version 2 programs are validated by the core before the
    // backend sees them (scan_test.rs covers valid programs).
    let scan = r#"{"runtime_version": 2, "name": "scan", "inputs": [], "outputs": [], "length": 1, "body": {}}"#;
    let error = g0_ir::plugin::serve_with(&CubeClBackend, &[], || Ok(scan.into())).unwrap_err();
    assert!(error.contains("Scan") || error.contains("body"), "{error}");
}

// verifies: REQ-CUBECL-002
// verifies: REQ-CUBECL-013
#[test]
fn pins_actual_corpus_split() {
    let corpus = Corpus::load(corpus_path()).unwrap();
    let reports = corpus.check_backend(&CubeClBackend).unwrap();
    assert_eq!(reports.len(), 40);
    assert_eq!(
        conformance::accepted(&reports),
        [
            "dense_relu_softmax",
            "dense_linear",
            "standalone_activation",
            "reshape_to_rank4",
            "attention_block",
            "range_positions",
            "expand_matmul_weights",
            "unsupported_reduce_mean"
        ]
    );
}

// verifies: REQ-CUBECL-002
#[test]
fn target_profile_pins_candidate_corpus_split() {
    let profile = Capabilities::from_profile_json(include_str!("target-profile.json")).unwrap();
    assert_eq!(
        Capabilities::from_profile_json(&profile.to_profile_json()).unwrap(),
        profile
    );
    let corpus = Corpus::load(corpus_path()).unwrap();
    let reports = corpus.check_profile(&profile).unwrap();
    assert_eq!(reports.len(), 40);
    assert_eq!(
        conformance::accepted(&reports),
        [
            "dense_relu_softmax",
            "dense_linear",
            "reshape_to_rank4",
            "attention_block",
            "range_positions",
            "expand_matmul_weights",
            "unsupported_reduce_mean",
        ]
    );
}

#[cfg(target_os = "macos")]
// verifies: REQ-CUBECL-003
// verifies: REQ-CUBECL-007
// verifies: REQ-CUBECL-013
#[test]
fn executes_every_admitted_corpus_case() {
    use g0_ir::{EmitOptions, RuntimeTensor};
    use g0_ir_cubecl::CubeClSession;

    let directory = corpus_path();
    let corpus = Corpus::load(&directory).unwrap();
    let reports = corpus.check_backend(&CubeClBackend).unwrap();
    for name in conformance::accepted(&reports) {
        let case = corpus.case(name).unwrap();
        let inputs: Vec<_> = case
            .graph
            .inputs
            .iter()
            .map(|id| {
                let v = &case.graph.values[id.0];
                let value = case
                    .inputs
                    .iter()
                    .find(|(name, _)| Some(name) == v.name.as_ref())
                    .unwrap()
                    .1
                    .clone();
                RuntimeTensor {
                    dtype: v.tensor.dtype.clone(),
                    shape: v.tensor.shape.clone(),
                    value,
                }
            })
            .collect();
        let opts = EmitOptions::new().with_weights_dir(&directory);
        let mut session = CubeClSession::prepare(&case.graph, &opts, 0).unwrap();
        let outputs = session
            .execute(&inputs)
            .unwrap()
            .into_iter()
            .map(|v| (v.shape, v.value))
            .collect::<Vec<_>>();
        case.compare_typed("cubecl", &outputs, 0.0).unwrap();
    }
}
