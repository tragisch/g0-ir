//! End to end: G0-IR graphs run on nm_lib through its C API and agree with
//! G0-IR's reference executor. Needs nm_lib's static archive:
//! `cargo test -p g0-ir-nm_lib --features ffi --test nm_lib_session`.
#![cfg(feature = "ffi")]

use std::path::PathBuf;

use g0_ir::serialization::json;
use g0_ir::{
    DType, Graph, ReferenceExecutor, TensorData, TensorType, TensorValue, ValueId,
    WeightPackageBuilder, WeightStorageDType,
};
use g0_ir_nm_lib::session::{
    write_model_dir, write_model_dir_with_weights_root, NmLibError, NmLibSession, WEIGHTS_FILE,
};

const TOLERANCE: f32 = 1e-4;

// clarifies: REQ-NMLIB-004
// clarifies: REQ-NMLIB-005
#[test]
fn rejects_duplicate_names_and_mismatched_batches() {
    let mut graph = Graph::new("multi");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [1, 2]))
        .unwrap();
    let y = graph
        .input("y", TensorType::new(DType::Float32, [1, 2]))
        .unwrap();
    let z = graph.add("sum", x, y).unwrap();
    graph.set_output(z).unwrap();
    let session = NmLibSession::from_graph(&graph, &scratch("batch_names")).unwrap();
    let repeated = [
        ("x", TensorValue::F32(vec![1.0; 2])),
        ("x", TensorValue::F32(vec![1.0; 2])),
    ];
    assert!(matches!(
        session.predict_typed(&repeated),
        Err(NmLibError::Inputs(_))
    ));
    let mismatched = [
        ("x", TensorValue::F32(vec![1.0; 2])),
        ("y", TensorValue::F32(vec![1.0; 4])),
    ];
    assert!(matches!(
        session.predict_typed_batches(&mismatched),
        Err(NmLibError::Inputs(_))
    ));

    graph.values[y.0].name = Some("x".into());
    let dir = scratch("duplicate_model_names");
    std::fs::create_dir_all(&dir).unwrap();
    let path = dir.join("model.g0-ir.json");
    std::fs::write(&path, json::to_json(&graph)).unwrap();
    assert!(matches!(
        NmLibSession::import(&path),
        Err(NmLibError::Inputs(_))
    ));
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::var_os("TEST_TMPDIR")
        .map(PathBuf::from)
        .or_else(|| option_env!("CARGO_TARGET_TMPDIR").map(PathBuf::from))
        .expect("Bazel or Cargo test directory")
        .join("nm_lib_session")
        .join(name);
    let _ = std::fs::remove_dir_all(&dir);
    dir
}

fn values(count: usize, salt: usize) -> Vec<f32> {
    (0..count)
        .map(|index| (((index * 37 + salt * 101 + 13) % 97) as f32 / 97.0) - 0.5)
        .collect()
}

struct Builder {
    graph: Graph,
    salt: usize,
}

impl Builder {
    fn new(name: &str) -> Self {
        Self {
            graph: Graph::new(name),
            salt: 0,
        }
    }

    fn constant(&mut self, name: String, shape: &[usize]) -> ValueId {
        self.salt += 1;
        let count = shape.iter().product();
        self.graph
            .constant_f32(
                name,
                TensorType::new(DType::Float32, shape.to_vec()),
                values(count, self.salt),
            )
            .unwrap()
    }

    fn dense(&mut self, name: &str, x: ValueId, units: usize) -> ValueId {
        let features = *self.graph.values[x.0].tensor.shape.last().unwrap();
        let w = self.constant(format!("{name}.weight"), &[features, units]);
        let b = self.constant(format!("{name}.bias"), &[units]);
        let y = self.graph.matmul(format!("{name}.matmul"), x, w).unwrap();
        self.graph.add(format!("{name}.add"), y, b).unwrap()
    }
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{name}: output length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= TOLERANCE,
            "{name}: output {index} is {a}, reference {e}"
        );
    }
}

fn run_both(name: &str, graph: &Graph, input: &[f32]) {
    let session = NmLibSession::from_graph(graph, &scratch(name)).unwrap();
    let actual = session.predict(input).unwrap();
    let expected = ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute(&[("input", input)])
        .unwrap();
    assert_close(name, &actual, &expected);

    // One full batch and a final partial batch.
    let mut extended = input.to_vec();
    extended.extend_from_slice(&input[..8]);
    let batched = session
        .predict_typed_batches(&[("input", TensorValue::F32(extended))])
        .unwrap();
    assert_close(name, &batched, &[&expected[..], &expected[..5]].concat());

    let exported = scratch("export").with_extension("json");
    session.export_g0_ir(&exported).unwrap();
    let graph = json::from_json(&std::fs::read_to_string(&exported).unwrap()).unwrap();
    let reloaded = ReferenceExecutor::new(graph).unwrap();
    assert_close(
        name,
        &reloaded.execute(&[("input", input)]).unwrap(),
        &expected,
    );
}

// verifies: REQ-NMLIB-005
// verifies: REQ-NMLIB-006
#[test]
fn mlp_matches_the_reference_executor() {
    let batch = 4;
    let mut b = Builder::new("mlp");
    let x = b
        .graph
        .input("input", TensorType::new(DType::Float32, vec![batch, 8]))
        .unwrap();
    let h = b.dense("l0", x, 16);
    let h = b.graph.relu("l0.relu", h).unwrap();
    let h = b.dense("l1", h, 12);
    let h = b.graph.tanh("l1.tanh", h).unwrap();
    let y = b.dense("l2", h, 5);
    let y = b.graph.softmax("l2.softmax", y).unwrap();
    b.graph.set_output(y).unwrap();

    run_both("mlp", &b.graph, &values(batch * 8, 7));
}

// verifies: REQ-NMLIB-003
#[test]
fn model_dir_keeps_weights_in_the_package() {
    let mut b = Builder::new("package");
    let x = b
        .graph
        .input("input", TensorType::new(DType::Float32, vec![1, 3]))
        .unwrap();
    let y = b.dense("l0", x, 2);
    b.graph.set_output(y).unwrap();

    let dir = scratch("package");
    let written = write_model_dir(&b.graph, &dir).unwrap();
    assert!(written
        .values
        .iter()
        .all(|value| !matches!(value.data, Some(TensorData::Float32(_)))));
    assert!(dir.join(WEIGHTS_FILE).is_file());
    let session = NmLibSession::load(&dir).unwrap();
    assert_eq!(session.input_shape(), &[1, 3]);
    assert_eq!(session.predict(&[1.0, 2.0, 3.0]).unwrap().len(), 2);
    assert!(matches!(
        session.predict(&[1.0, 2.0]),
        Err(NmLibError::InputShape { .. })
    ));
}

// verifies: REQ-NMLIB-004
#[test]
fn supported_corpus_runs_through_ffi() {
    use g0_ir::conformance::{accepted, Corpus};
    let root = if std::env::var_os("TEST_SRCDIR").is_some() {
        PathBuf::from(".")
    } else {
        PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
    };
    let corpus = Corpus::load(root.join("crates/g0-ir/tests/fixtures/conformance")).unwrap();
    let reports = corpus.check_profile(&g0_ir_nm_lib::capabilities()).unwrap();
    for name in accepted(&reports) {
        let case = corpus.case(name).unwrap();
        let dir = scratch(&format!("corpus_{name}"));
        write_model_dir_with_weights_root(&case.graph, corpus.directory(), &dir)
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        let session = NmLibSession::load(&dir).unwrap_or_else(|error| panic!("{name}: {error}"));
        let actual = session
            .predict_typed(&case.named_inputs())
            .unwrap_or_else(|error| panic!("{name}: {error}"));
        case.compare(&actual)
            .unwrap_or_else(|error| panic!("nm_lib: {error}"));
    }
}
