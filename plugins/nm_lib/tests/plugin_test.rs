use std::fs;
use std::path::PathBuf;

use g0_ir::conformance::{self, Corpus, Verdict};
use g0_ir::serialization::json;
use g0_ir::{Backend, Capabilities, DType, EmitOptions, Graph, Operation, TensorType};
use g0_ir_nm_lib::{capabilities, prepare_nm_lib, NmLibBackend};

// verifies: REQ-CAP-010
#[test]
fn nm_lib_profile_roundtrips_and_prepares_graphs() {
    let caps = capabilities();
    for dtype in [DType::Float16, DType::BFloat16] {
        assert!(caps.supports_dtype(&dtype) && caps.promotes_dtype(&dtype));
    }
    assert!(!caps.promotes_dtype(&DType::Float32));
    assert!(!caps.supports_dtype(&DType::Float64));
    assert_eq!(
        Capabilities::from_profile_json(&caps.to_profile_json()).unwrap(),
        caps
    );

    let mut graph = Graph::new("linear");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![1, 2]))
        .unwrap();
    let w = graph
        .constant_f32(
            "w",
            TensorType::new(DType::Float32, vec![2, 2]),
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
    let y = graph.matmul("y", x, w).unwrap();
    graph.set_output(y).unwrap();

    let plan = prepare_nm_lib(&graph).unwrap();
    let emitted = NmLibBackend.emit(&graph, &EmitOptions::new()).unwrap();
    assert_eq!(
        emitted,
        g0_ir::BackendOutput::Text(json::to_json(plan.graph()))
    );
}

// clarifies: REQ-NMLIB-001
#[test]
fn nm_lib_profile_admits_only_supported_operations() {
    let caps = capabilities();
    assert!(caps.supports_operation(&Operation::Conv2D));
    assert!(caps.supports_operation(&Operation::MatMul));
    assert!(!caps.supports_operation(&Operation::Exp));
    assert!(!caps.supports_operation(&Operation::AveragePool2D));
}

/// The corpus G0-IR generates (`tests/conformance_corpus.rs`). Bazel runs
/// tests from the runfiles root, where the corpus sits at its workspace path.
fn corpus_directory() -> PathBuf {
    if std::env::var_os("TEST_SRCDIR").is_some() {
        PathBuf::from("crates/g0-ir/tests/fixtures/conformance")
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR"))
            .join("../../crates/g0-ir/tests/fixtures/conformance")
    }
}

/// The conformance contract of `docs/specifications/conformance.md`: the nm_lib profile
/// accepts exactly the cases the corpus marks `supported` and rejects the
/// others with a capability error. nm_lib resolves `.girw` weights itself,
/// so only the profile is checked here; `nm_lib_session.rs` (feature `ffi`)
/// runs graphs on nm_lib.
// verifies: REQ-NMLIB-001
#[test]
fn committed_nm_lib_profile_matches_conformance_corpus_split() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let reports = corpus.check_profile(&capabilities()).unwrap();
    for (case, report) in corpus.cases().iter().zip(&reports) {
        match (&report.verdict, case.nm_lib_support) {
            (Verdict::Accepted, true) | (Verdict::RejectedByProfile(_), false) => {}
            (verdict, supported) => {
                panic!("{}: supported = {supported}, but {verdict:?}", case.name)
            }
        }
    }
    assert_eq!(
        conformance::accepted(&reports).len(),
        corpus
            .cases()
            .iter()
            .filter(|case| case.nm_lib_support)
            .count()
    );
}

fn nm_lib_directory() -> PathBuf {
    std::env::var_os("NM_LIB_DIR")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            let root = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
            let sibling = root.join("../../../NN [C]/app/nm_lib");
            if sibling.is_dir() {
                sibling
            } else {
                root.join("../../../../../C/03_Projects/14_NN/app/nm_lib")
            }
        })
}

// clarifies: REQ-NMLIB-001
#[test]
fn committed_nm_lib_profile_matches_the_one_nm_lib_publishes() {
    let published = nm_lib_directory().join("tests/fixtures/nm_lib.profile.json");
    let Ok(published) = fs::read_to_string(&published) else {
        eprintln!(
            "skipping: nm_lib profile unavailable at {}",
            published.display()
        );
        return;
    };
    let committed = include_str!("../src/nm_lib.profile.json");
    // Normalize only the field name owned by the external nm_lib fixture.
    let published = published.replacen(r#""graphir":"#, r#""g0_ir":"#, 1);
    // The FFI adapter exposes one output, even while the upstream profile
    // omits the field and therefore defaults to multiple outputs.
    let adapter_override = "  \"supports_multiple_outputs\": false,\n";
    assert!(committed.contains(adapter_override));
    let expected = if published.contains(adapter_override) {
        published
    } else {
        published.replacen(
            "  \"supports_quantization\"",
            &format!("{adapter_override}  \"supports_quantization\""),
            1,
        )
    };
    assert_eq!(
        committed, expected,
        "nm_lib profile differs beyond the adapter's field name and single-output restriction"
    );
}

// clarifies: REQ-NMLIB-001
#[test]
fn nm_lib_rejects_multiple_outputs_and_state() {
    let mut graph = Graph::new("state");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [1]))
        .unwrap();
    graph.set_output(x).unwrap();
    graph.state.push(g0_ir::StatePair::new(0, 0));
    assert!(g0_ir_nm_lib::prepare_nm_lib(&graph).is_err());
    graph.state.clear();
    graph.outputs.push(x);
    assert!(matches!(
        g0_ir_nm_lib::capabilities().check(&graph),
        Err(g0_ir::BackendError::RequiresSingleOutput { .. })
    ));
}

// verifies: REQ-NMLIB-002
#[test]
fn no_optimize_hands_nm_lib_the_graph_as_given() {
    let mut graph = Graph::new("dead_relu");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![1, 2]))
        .unwrap();
    let y = graph.relu("y", x).unwrap();
    graph.relu("dead", x).unwrap();
    graph.set_output(y).unwrap();

    let emitted = |options: EmitOptions| match NmLibBackend.emit(&graph, &options).unwrap() {
        g0_ir::BackendOutput::Text(text) => text,
        other => panic!("unexpected output {other:?}"),
    };
    assert!(!emitted(EmitOptions::new()).contains("\"dead\""));
    assert!(emitted(EmitOptions::new().with_no_optimize(true)).contains("\"dead\""));
    assert_eq!(
        emitted(EmitOptions::new()),
        json::to_json(prepare_nm_lib(&graph).unwrap().graph())
    );
    assert!(NmLibBackend
        .emit(&graph, &EmitOptions::new().with_weights_dir("."))
        .is_err());
    assert!(NmLibBackend
        .emit(&graph, &EmitOptions::new().with_args(["extra".into()]))
        .is_err());
}
