//! Trained-model fixtures written by `examples/trained_fixtures.rs`: the saved
//! Burn CPU outputs are the oracle for the reference executor and for
//! generated Rust (DES-BURN-004).

use std::fmt::Write as _;
use std::path::PathBuf;
use std::process::Command;

use g0_ir::{
    Backend, BackendOutput, EmitOptions, Graph, Operation, ReferenceExecutor, TensorValue,
};
use serde_json::Value;

const MODELS: [&str; 4] = ["mlp", "cnn", "block", "block_masked"];

fn fixtures() -> PathBuf {
    match std::env::var_os("TEST_SRCDIR") {
        Some(_) => PathBuf::from("tests/fixtures"),
        None => PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures"),
    }
}

struct Fixture {
    name: String,
    graph: Graph,
    expected: Value,
}

fn load(name: &str) -> Fixture {
    let directory = fixtures();
    let graph = std::fs::read_to_string(directory.join(format!("{name}.json"))).unwrap();
    let expected =
        std::fs::read_to_string(directory.join(format!("{name}-expected.json"))).unwrap();
    Fixture {
        name: name.to_string(),
        graph: g0_ir::serialization::json::from_json(&graph).unwrap(),
        expected: serde_json::from_str(&expected).unwrap(),
    }
}

fn floats(value: &Value) -> Vec<f32> {
    value
        .as_array()
        .unwrap()
        .iter()
        .map(|v| v.as_f64().unwrap() as f32)
        .collect()
}

impl Fixture {
    fn inputs(&self) -> Vec<(String, TensorValue)> {
        self.expected["inputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|input| {
                let name = input["name"].as_str().unwrap().to_string();
                let value = match input["dtype"].as_str().unwrap() {
                    "float32" => TensorValue::F32(floats(&input["data"])),
                    "bool" => TensorValue::Bool(
                        input["data"]
                            .as_array()
                            .unwrap()
                            .iter()
                            .map(|v| v.as_bool().unwrap())
                            .collect(),
                    ),
                    other => panic!("{other}"),
                };
                (name, value)
            })
            .collect()
    }

    fn outputs(&self) -> Vec<Vec<f32>> {
        self.expected["outputs"]
            .as_array()
            .unwrap()
            .iter()
            .map(|output| floats(&output["data"]))
            .collect()
    }

    fn compare(&self, engine: &str, actual: &[Vec<f32>]) {
        let absolute = self.expected["tolerance"]["absolute"].as_f64().unwrap() as f32;
        let relative = self.expected["tolerance"]["relative"].as_f64().unwrap() as f32;
        let expected = self.outputs();
        assert_eq!(
            expected.len(),
            actual.len(),
            "{}/{engine}: outputs",
            self.name
        );
        for (output, (e, a)) in expected.iter().zip(actual).enumerate() {
            assert_eq!(
                e.len(),
                a.len(),
                "{}/{engine}: output {output} length",
                self.name
            );
            for (i, (x, y)) in e.iter().zip(a).enumerate() {
                assert!(
                    (x - y).abs() <= absolute + relative * x.abs(),
                    "{}/{engine}: output {output}[{i}]: Burn {x}, {engine} {y}",
                    self.name
                );
            }
        }
    }
}

// verifies: REQ-BURN-006
#[test]
fn trained_models_run_in_inference_form() {
    let allowed = [
        Operation::Input,
        Operation::Constant,
        Operation::MatMul,
        Operation::Add,
        Operation::Sub,
        Operation::Mul,
        Operation::Div,
        Operation::Reshape,
        Operation::Transpose,
        Operation::ReLU,
        Operation::Softmax,
        Operation::Where,
        Operation::BatchNorm2D,
        Operation::LayerNorm,
        Operation::Conv2D,
        Operation::MaxPool2D,
        Operation::Expand,
        Operation::Not,
    ];
    for name in MODELS {
        let fixture = load(name);
        for node in &fixture.graph.nodes {
            assert!(
                allowed.contains(&node.operation),
                "{name}: unexpected {:?} (dropout, gradient or state update?)",
                node.operation
            );
        }
        assert!(fixture.graph.state.is_empty(), "{name}: state update");
        // The graph uses the trained running statistics.
        for (path, trained) in fixture.expected["running_statistics"].as_object().unwrap() {
            let value = fixture
                .graph
                .values
                .iter()
                .find(|v| v.name.as_deref() == Some(path.as_str()))
                .unwrap_or_else(|| panic!("{name}: {path} missing"));
            let Some(g0_ir::TensorData::Float32(data)) = &value.data else {
                panic!("{name}: {path} has no inline data");
            };
            assert_eq!(data, &floats(trained), "{name}: {path}");
            let initial = if path.ends_with("running_mean") {
                0.0
            } else {
                1.0
            };
            assert!(
                data.iter().all(|v| *v != initial),
                "{name}: {path} is untrained"
            );
        }
        let inputs = fixture.inputs();
        let named: Vec<_> = inputs
            .iter()
            .map(|(n, v)| (n.as_str(), v.clone()))
            .collect();
        let actual = ReferenceExecutor::new(fixture.graph.clone())
            .unwrap()
            .execute_typed_outputs(&named)
            .unwrap()
            .into_iter()
            .map(|v| match v {
                TensorValue::F32(v) => v,
                other => panic!("{other:?}"),
            })
            .collect::<Vec<_>>();
        fixture.compare("reference", &actual);
    }
    let cnn = load("cnn");
    assert!(
        cnn.expected["running_statistics"]
            .as_object()
            .unwrap()
            .len()
            == 2
    );
}

fn rustc() -> Command {
    match std::env::var_os("G0_IR_RUSTC") {
        Some(path) => Command::new(path),
        None => Command::new(std::env::var_os("RUSTC").unwrap_or_else(|| "rustc".into())),
    }
}

// clarifies: REQ-BURN-007
#[test]
fn generated_rust_matches_the_burn_oracle() {
    let backend = g0_ir::backends::rust::RustBackend;
    let directory = std::env::temp_dir().join(format!("g0-ir-burn-rust-{}", std::process::id()));
    std::fs::create_dir_all(&directory).unwrap();
    for no_optimize in [false, true] {
        let mut source = String::new();
        let mut main = String::from("fn main() {\n");
        let fixtures: Vec<_> = MODELS.iter().map(|name| load(name)).collect();
        for fixture in &fixtures {
            let name = &fixture.name;
            let options = EmitOptions::new().with_no_optimize(no_optimize);
            let BackendOutput::Text(code) = backend.emit(&fixture.graph, &options).unwrap() else {
                panic!("{name}: no text output");
            };
            writeln!(source, "mod {name} {{\n{code}\n}}").unwrap();
            let arguments = fixture
                .inputs()
                .iter()
                .map(|(_, value)| match value {
                    TensorValue::F32(v) => format!("&{v:?}"),
                    TensorValue::Bool(v) => format!("&{v:?}"),
                    other => panic!("{other:?}"),
                })
                .collect::<Vec<_>>()
                .join(", ");
            writeln!(
                main,
                "println!(\"{{:?}}\", {name}::run_{name}({arguments}));"
            )
            .unwrap();
        }
        std::fs::write(directory.join("models.rs"), source + &main + "}\n").unwrap();
        let binary = directory.join("models");
        let build = rustc()
            .args(["--edition=2021", "-O", "-Awarnings"])
            .arg(directory.join("models.rs"))
            .arg("-o")
            .arg(&binary)
            .output()
            .unwrap();
        assert!(
            build.status.success(),
            "{}",
            String::from_utf8_lossy(&build.stderr)
        );
        let run = Command::new(&binary).output().unwrap();
        assert!(
            run.status.success(),
            "{}",
            String::from_utf8_lossy(&run.stderr)
        );
        let stdout = String::from_utf8(run.stdout).unwrap();
        let lines: Vec<_> = stdout.lines().collect();
        assert_eq!(lines.len(), fixtures.len());
        for (fixture, line) in fixtures.iter().zip(lines) {
            let values: Vec<f32> = line
                .trim_matches(|c| c == '[' || c == ']')
                .split(", ")
                .map(|v| v.parse().unwrap())
                .collect();
            let engine = if no_optimize {
                "rust-unoptimized"
            } else {
                "rust"
            };
            fixture.compare(engine, &[values]);
        }
    }
    std::fs::remove_dir_all(&directory).unwrap();
}
