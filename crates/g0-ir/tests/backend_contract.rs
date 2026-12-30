//! The backend contract: the `Backend` trait, `Capabilities`, the CLI
//! registry, and the plugin protocol's in-process half.

use std::fs;
use std::path::{Path, PathBuf};

use g0_ir::backends;
use g0_ir::serialization::json;
use g0_ir::{
    Backend, BackendError, BackendOutput, Capabilities, DType, EmitOptions, FileWeightResolver,
    Graph, Operation, OperationLimits, OutputFile, ProfileRule, TensorType, WeightStorageDType,
};

/// The repository root: Cargo's manifest directory, or under Bazel the
/// runfiles directory the test runs in.
fn root() -> PathBuf {
    let manifest = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    if manifest.join("tests/fixtures").is_dir() {
        manifest
    } else {
        PathBuf::from("crates/g0-ir")
    }
}

fn fixture_dir() -> PathBuf {
    root().join("tests/fixtures")
}

/// Every graph file under `tests/fixtures` (and the conformance corpus) that
/// parses and validates, with the directory its weight packages live in.
fn corpus() -> Vec<(String, Graph, PathBuf)> {
    let mut graphs = Vec::new();
    for directory in [fixture_dir(), fixture_dir().join("conformance")] {
        let mut entries = fs::read_dir(&directory)
            .unwrap()
            .map(|entry| entry.unwrap().path())
            .filter(|path| {
                path.extension()
                    .is_some_and(|extension| extension == "json")
            })
            .collect::<Vec<_>>();
        entries.sort();
        for path in entries {
            let Ok(graph) = json::from_json(&fs::read_to_string(&path).unwrap()) else {
                continue;
            };
            if graph
                .validate_with_resolver(&FileWeightResolver::new(&directory))
                .is_ok()
            {
                graphs.push((path.display().to_string(), graph, directory.clone()));
            }
        }
    }
    assert!(graphs.len() > 30, "corpus has {} graphs", graphs.len());
    graphs
}

// verifies: REQ-CLI-006
#[test]
fn builtin_backends_have_distinct_valid_names() {
    let names = backends::builtin().map(|backend| backend.name());
    assert_eq!(names, ["rust"]);
    for backend in backends::builtin() {
        assert!(!backend.description().is_empty());
        assert!(backend
            .name()
            .bytes()
            .all(|byte| byte.is_ascii_lowercase() || byte == b'_'));
    }
}

// verifies: REQ-CAP-001
#[test]
fn capabilities_round_trip_through_their_profile_json() {
    for backend in backends::builtin() {
        let capabilities = backend.capabilities();
        let profile = capabilities.to_profile_json();
        assert_eq!(
            Capabilities::from_profile_json(&profile).unwrap(),
            capabilities,
            "{profile}"
        );
        assert_eq!(
            Capabilities::from_profile_json(&profile)
                .unwrap()
                .to_profile_json(),
            profile
        );
    }
    let custom = Capabilities::new("custom")
        .with_opset_versions([2])
        .with_operations([Operation::Input, Operation::Conv2D])
        .with_dtypes([DType::Float32, DType::Float16])
        .with_promoted_dtypes([DType::Float16])
        .with_external_weights([WeightStorageDType::Float16])
        .with_limits(
            Operation::Conv2D,
            OperationLimits::new()
                .with_allowed("groups", [g0_ir::AttributeValue::Int(1)])
                .with_rule(ProfileRule::BiasRequired),
        );
    assert_eq!(
        Capabilities::from_profile_json(&custom.to_profile_json()).unwrap(),
        custom
    );
    assert!(matches!(
        Capabilities::from_profile_json_for(&custom.to_profile_json(), "other"),
        Err(g0_ir::ProfileError::WrongBackend(name)) if name == "custom"
    ));
}

// verifies: REQ-CAP-002
// verifies: REQ-CAP-003
// verifies: REQ-DYN-004
#[test]
fn profiles_without_the_newer_keys_keep_their_old_meaning() {
    let old = r#"{"profile_version": 1, "backend": "old", "dtypes": ["float32"],
        "supports_quantization": false, "supports_external_weights": true,
        "requires_constant_data": true, "operations": [{"name": "Input"}]}"#;
    let capabilities = Capabilities::from_profile_json(old).unwrap();
    assert_eq!(capabilities.opset_versions, [1, 2, 3, 4]);
    assert_eq!(capabilities.format_versions, [1, 2, 3, 4]);
    assert!(capabilities.supports_multiple_outputs);
    assert!(capabilities.promoted_dtypes.is_empty());
    let roundtrip = Capabilities::from_profile_json(&capabilities.to_profile_json()).unwrap();
    assert_eq!(roundtrip, capabilities);
    let mut graph = Graph::new("legacy_profile");
    let input = graph
        .input("x", TensorType::new(DType::Float32, [1]))
        .unwrap();
    graph.set_output(input).unwrap();
    for version in 1..=4 {
        graph.opset_version = version;
        capabilities.check(&graph).unwrap();
        roundtrip.check(&graph).unwrap();
    }
    graph.opset_version = 5;
    assert!(matches!(
        roundtrip.check(&graph),
        Err(BackendError::UnsupportedOpsetVersion { version: 5, .. })
    ));
    assert_eq!(
        Capabilities::from_profile_json(&old.replacen('{', r#"{"future":true,"#, 1)).unwrap(),
        capabilities
    );
    // Every storage dtype that existed before the key, but not the later `float64`.
    assert_eq!(
        capabilities.external_storage_dtypes,
        WeightStorageDType::ALL
            .iter()
            .filter(|dtype| **dtype != WeightStorageDType::Float64)
            .cloned()
            .collect::<Vec<_>>()
    );
    assert!(matches!(
        Capabilities::from_profile_json(&old.replace("\"Input\"", "\"Bogus\"")),
        Err(g0_ir::ProfileError::UnknownOperation(_))
    ));
}

// verifies: REQ-CAP-003
#[test]
fn malformed_profiles_reject_invalid_contract_fields() {
    use g0_ir::ProfileError;
    let sample = fs::read_to_string(fixture_dir().join("sample.profile.json")).unwrap();
    let parse = |from: &str, to: &str| {
        assert!(sample.contains(from));
        Capabilities::from_profile_json(&sample.replacen(from, to, 1)).unwrap_err()
    };
    assert!(matches!(
        parse("profile_version\": 1", "profile_version\": 2"),
        ProfileError::Json(g0_ir::JsonError::UnsupportedVersion(2))
    ));
    for bad in ["0", "-1", "4294967296"] {
        assert!(matches!(
            parse("[3, 4]", &format!("[{bad}]")),
            ProfileError::UnknownVersion(_)
        ));
    }
    assert!(matches!(
        parse("float32", "unknown"),
        ProfileError::UnknownDType(_)
    ));
    assert!(matches!(
        parse(
            r#""promoted_dtypes": ["bfloat16""#,
            r#""promoted_dtypes": ["float64""#
        ),
        ProfileError::UnknownDType(_)
    ));
    assert!(matches!(
        parse("float_inputs", "unknown"),
        ProfileError::UnknownRule(_)
    ));
    assert!(matches!(parse("allowed", "missing"), ProfileError::Json(_)));
}

/// The contract in `Backend`'s documentation: a backend's capabilities never
/// reject a graph the backend accepts.
// verifies: REQ-CAP-008
#[test]
fn builtin_capabilities_accept_everything_the_backend_emits() {
    let mut accepted = 0;
    for (name, graph, _) in corpus() {
        for backend in backends::builtin() {
            if backend.emit(&graph, &EmitOptions::new()).is_ok() {
                accepted += 1;
                let plan = backends::prepare(&graph, &backend.capabilities()).unwrap();
                backend
                    .capabilities()
                    .check_validated(plan.graph())
                    .unwrap();
                if let Err(error) = backend.capabilities().check(&graph) {
                    panic!(
                        "{}: {name}: emits, but capabilities reject: {error}",
                        backend.name()
                    );
                }
            }
        }
    }
    assert!(accepted >= 20, "only {accepted} accepted cases");
}

// clarifies: REQ-CAP-008
#[test]
fn the_trait_and_the_free_functions_emit_the_same_code() {
    for (name, graph, directory) in corpus() {
        let options = EmitOptions::new().with_weights_dir(&directory);
        let resolver = FileWeightResolver::new(&directory);
        let expected = [(
            "rust",
            g0_ir::backends::rust::emit_with_resolver(&graph, &resolver),
        )];
        for (backend, expected) in expected {
            let backend = backends::builtin()
                .into_iter()
                .find(|candidate| candidate.name() == backend)
                .unwrap();
            let actual = backend.emit(&graph, &options).map(|output| match output {
                BackendOutput::Text(text) => text,
                other => panic!("{other:?}"),
            });
            assert_eq!(actual, expected, "{}: {name}", backend.name());
        }
    }
}

fn linear(opset_outputs: usize) -> Graph {
    let mut graph = Graph::new("linear");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![1, 2]))
        .unwrap();
    let weights = graph
        .constant_f32(
            "weights",
            TensorType::new(DType::Float32, vec![2, 2]),
            vec![1.0, 2.0, 3.0, 4.0],
        )
        .unwrap();
    let output = graph.matmul("output", input, weights).unwrap();
    graph.set_output(output).unwrap();
    if opset_outputs > 1 {
        let second = graph.relu("second", output).unwrap();
        graph.set_output(second).unwrap();
    }
    graph
}

// verifies: REQ-CAP-004
// verifies: REQ-CAP-005
#[test]
fn check_reports_each_capability_in_a_fixed_order() {
    let all = Capabilities::new("all")
        .with_opset_versions([1, 2, 3, 4])
        .with_operations(Operation::ALL.iter().cloned())
        .with_dtypes(DType::ALL.iter().cloned())
        .with_multiple_outputs(true);
    all.check(&linear(1)).unwrap();
    all.check(&linear(2)).unwrap();

    assert!(matches!(
        Capabilities::new("none").check(&linear(1)),
        Err(BackendError::UnsupportedOpsetVersion { version: 1, .. })
    ));
    let mut single = all.clone();
    single.supports_multiple_outputs = false;
    assert!(matches!(
        single.check(&linear(2)),
        Err(BackendError::RequiresSingleOutput { .. })
    ));
    let mut no_matmul = all.clone();
    let mut missing = linear(1);
    missing.values[1].data = None;
    assert!(matches!(
        all.clone()
            .with_constant_data_required(true)
            .check(&missing),
        Err(BackendError::MissingConstantData {
            value: g0_ir::ValueId(1),
            ..
        })
    ));
    all.clone()
        .with_constant_data_required(false)
        .check(&missing)
        .unwrap();
    no_matmul
        .operations
        .retain(|operation| *operation != Operation::MatMul);
    let error = no_matmul.check(&linear(1)).unwrap_err();
    assert_eq!(
        error.to_string(),
        "all backend does not support MatMul at node n2"
    );
    let mut float16_only = all.clone();
    float16_only.dtypes = vec![DType::Float16];
    assert!(matches!(
        float16_only.check(&linear(1)),
        Err(BackendError::UnsupportedDType {
            dtype: DType::Float32,
            ..
        })
    ));
    assert!(matches!(
        all.check(&{
            let mut graph = linear(1);
            graph.nodes.pop();
            graph
        }),
        Err(BackendError::Validation(_))
    ));
}

/// A backend that writes files, for the CLI's `--out` handling.
struct Files {
    path: &'static str,
}

impl Backend for Files {
    fn name(&self) -> &str {
        "files"
    }

    fn description(&self) -> &str {
        "write one file per node"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new("files")
            .with_opset_versions([1, 2, 3, 4])
            .with_operations(Operation::ALL.iter().cloned())
            .with_dtypes(DType::ALL.iter().cloned())
    }

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        self.capabilities().check(graph)?;
        let mut files = graph
            .nodes
            .iter()
            .map(|node| {
                OutputFile::new(format!("nodes/n{}.txt", node.id.0), node.operation.as_str())
            })
            .collect::<Vec<_>>();
        files.push(OutputFile::new(self.path, options.args.join(" ")));
        Ok(BackendOutput::Files(files))
    }
}

/// Replaces the built-in `rust` backend.
struct FakeRust;

impl Backend for FakeRust {
    fn name(&self) -> &str {
        "rust"
    }

    fn description(&self) -> &str {
        "a replacement"
    }

    fn capabilities(&self) -> Capabilities {
        Capabilities::new("fake")
    }

    fn emit(&self, _: &Graph, _: &EmitOptions) -> Result<BackendOutput, BackendError> {
        Ok(BackendOutput::Text("replaced\n".to_string()))
    }
}

fn run(backends: &[&dyn Backend], args: &[&str]) -> Result<String, String> {
    let args = args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
    let graph = json::to_json(&linear(1));
    g0_ir::cli::run_args(&args, backends, |_| Ok(graph.clone()))
}

// verifies: REQ-RUST-010
// verifies: REQ-CLI-006
// verifies: REQ-PLG-006
#[test]
fn custom_backends_join_the_cli() {
    let files = Files { path: "args.txt" };
    let backends: [&dyn Backend; 2] = [&files, &FakeRust];
    let help = run(&backends, &["help"]).unwrap();
    assert!(help.contains("  files         write one file per node\n"));
    assert!(help.contains("  rust          a replacement\n"));
    assert_eq!(run(&backends, &["rust", "g.json"]).unwrap(), "replaced\n");
    assert!(run(&[], &["rust", "g.json"])
        .unwrap()
        .contains("pub fn run_linear("));

    let profile = run(&backends, &["capabilities", "files"]).unwrap();
    assert_eq!(
        Capabilities::from_profile_json(&profile).unwrap(),
        files.capabilities()
    );

    assert_eq!(
        run(&backends, &["files", "g.json"]).unwrap_err(),
        "files g.json: this backend writes files; pass --out <dir>"
    );
    let out = std::env::temp_dir().join(format!("g0-ir-contract-{}", std::process::id()));
    let _ = fs::remove_dir_all(&out);
    let listing = run(
        &backends,
        &[
            "files",
            "g.json",
            "--out",
            out.to_str().unwrap(),
            "--",
            "a",
            "b",
        ],
    )
    .unwrap();
    assert_eq!(listing.lines().count(), 4);
    assert_eq!(
        fs::read_to_string(out.join("nodes/n2.txt")).unwrap(),
        "MatMul"
    );
    assert_eq!(fs::read_to_string(out.join("args.txt")).unwrap(), "a b");
    fs::remove_dir_all(&out).unwrap();

    let escape = Files {
        path: "../escape.txt",
    };
    let error = run(&[&escape], &["files", "g.json", "--out", "unused"]).unwrap_err();
    assert!(error.contains("outside the output directory"), "{error}");
    assert!(!Path::new("unused").exists());

    assert!(run(&[], &["rust", "g.json", "--", "x"])
        .unwrap_err()
        .contains("unexpected argument `x`"));
    assert!(run(&[], &["rust", "g.json", "--out", "dir"])
        .unwrap_err()
        .contains("drop --out"));
    assert!(run(&[], &["check", "g.json", "--weights", "dir"]).is_err());
    assert!(run(&[], &["rust", "g.json", "--no-optimize", "--", "x"])
        .unwrap_err()
        .contains("unexpected argument `x`"));
}

// clarifies: REQ-CAP-008
#[test]
fn prepare_returns_optimized_graph_for_matching_capabilities() {
    let graph = linear(1);
    let plan = backends::prepare(&graph, &backends::rust::capabilities()).unwrap();
    assert_eq!(plan.graph().outputs.len(), 1);
    assert!(!plan.execution_order().is_empty());
}

// verifies: REQ-PLG-005
#[test]
fn serve_with_answers_the_plugin_protocol() {
    let backend = Files { path: "args.txt" };
    let args = |list: &[&str]| list.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
    let profile = g0_ir::plugin::serve_with(&backend, &args(&["--capabilities"]), || {
        panic!("--capabilities reads no input")
    })
    .unwrap();
    assert_eq!(
        Capabilities::from_profile_json(&profile).unwrap(),
        backend.capabilities()
    );

    let graph = json::to_json(&linear(1));
    assert!(
        g0_ir::plugin::serve_with(&backend, &[], || Ok(graph.clone()))
            .unwrap_err()
            .contains("pass --out")
    );
    assert!(
        g0_ir::plugin::serve_with(&backend, &[], || Ok("{".to_string()))
            .unwrap_err()
            .contains("JSON parse error")
    );
    let rust =
        g0_ir::plugin::serve_with(&backends::rust::RustBackend, &[], || Ok(graph.clone())).unwrap();
    assert_eq!(rust, backends::rust::emit(&linear(1)).unwrap());
}

/// Advertises runtime version 1 and returns the envelope it receives.
struct RuntimeEcho {
    operations: Vec<Operation>,
}

impl Backend for RuntimeEcho {
    fn name(&self) -> &str {
        "echo"
    }

    fn description(&self) -> &str {
        "return runtime envelopes"
    }

    fn capabilities(&self) -> Capabilities {
        let mut profile = Capabilities::new("echo")
            .with_opset_versions([5])
            .with_operations(self.operations.iter().cloned())
            .with_dtypes([DType::Float32])
            .with_limits(
                Operation::Softmax,
                OperationLimits::new().with_rule(ProfileRule::LastAxis),
            );
        profile.runtime_versions = vec![1];
        profile
    }

    fn emit(&self, _: &Graph, _: &EmitOptions) -> Result<BackendOutput, BackendError> {
        Ok(BackendOutput::Text("static".into()))
    }

    fn emit_runtime(
        &self,
        model: &g0_ir::RuntimeGraph,
        document: &str,
        _: &EmitOptions,
    ) -> Result<BackendOutput, BackendError> {
        assert_eq!(model.graph().inputs.len(), 2);
        Ok(BackendOutput::Text(document.into()))
    }
}

// verifies: REQ-PLG-005
#[test]
fn serve_with_passes_runtime_envelopes_only_to_advertising_backends() {
    let envelope = fs::read_to_string(fixture_dir().join("runtime-attention.json")).unwrap();
    let all = Operation::ALL.to_vec();
    let echo = RuntimeEcho { operations: all };
    // The envelope arrives unchanged; profile limits that need concrete shapes
    // are left to the backend.
    let output = g0_ir::plugin::serve_with(&echo, &[], || Ok(envelope.clone())).unwrap();
    assert_eq!(output, envelope);
    // Operations and dtypes are checked before the backend sees the model.
    let narrow = RuntimeEcho {
        operations: vec![Operation::Input, Operation::Constant, Operation::MatMul],
    };
    let error = g0_ir::plugin::serve_with(&narrow, &[], || Ok(envelope.clone())).unwrap_err();
    assert!(error.contains("Transpose"), "{error}");
    // A backend without runtime version 1 keeps rejecting envelopes.
    let files = Files { path: "args.txt" };
    let error = g0_ir::plugin::serve_with(&files, &[], || Ok(envelope.clone())).unwrap_err();
    assert!(error.contains("runtime_version 1"), "{error}");
    let error =
        g0_ir::plugin::serve_with(&backends::rust::RustBackend, &[], || Ok(envelope.clone()))
            .unwrap_err();
    assert!(error.contains("runtime_version 1"), "{error}");
    // Scan programs are not runtime version 1 envelopes.
    let scan = r#"{"runtime_version": 2, "name": "scan", "inputs": [], "outputs": [], "length": 1, "body": {}}"#;
    let error = g0_ir::plugin::serve_with(&echo, &[], || Ok(scan.to_string())).unwrap_err();
    assert!(error.contains("runtime_version 2"), "{error}");
}

/// Advertises runtime version 2 for bodies of Input, Add and ReLU.
struct ScanEcho;

impl Backend for ScanEcho {
    fn name(&self) -> &str {
        "scan-echo"
    }

    fn description(&self) -> &str {
        "return Scan programs"
    }

    fn capabilities(&self) -> Capabilities {
        let mut profile = Capabilities::new("scan-echo")
            .with_opset_versions([1, 2, 3, 4, 5])
            .with_operations([Operation::Input, Operation::Add, Operation::ReLU])
            .with_multiple_outputs(true)
            .with_dtypes([DType::Float32]);
        profile.runtime_versions = vec![2];
        profile
    }

    fn emit(&self, _: &Graph, _: &EmitOptions) -> Result<BackendOutput, BackendError> {
        Ok(BackendOutput::Text("static".into()))
    }

    fn emit_scan(
        &self,
        model: &g0_ir::ScanModel,
        document: &str,
        _: &EmitOptions,
    ) -> Result<BackendOutput, BackendError> {
        assert_eq!(
            model.input_names(),
            &["initial".to_string(), "sequence".to_string()]
        );
        assert_eq!(model.body().inputs.len(), 2);
        Ok(BackendOutput::Text(document.into()))
    }
}

fn scan_program(sample: Operation) -> String {
    let mut body = Graph::new("cell");
    let h = body
        .input("h", TensorType::new(DType::Float32, [2]))
        .unwrap();
    let x = body
        .input("x", TensorType::new(DType::Float32, [2]))
        .unwrap();
    let next = body.add("next", h, x).unwrap();
    let out = match sample {
        Operation::ReLU => body.relu("sample", next).unwrap(),
        _ => body.tanh("sample", next).unwrap(),
    };
    body.set_output(next).unwrap();
    body.set_output(out).unwrap();
    format!(
        r#"{{"runtime_version":2,"name":"scan","inputs":["initial","sequence"],"outputs":["final","samples"],"length":"steps","body":{}}}"#,
        json::to_json(&body)
    )
}

// verifies: REQ-PLG-005
#[test]
fn serve_with_passes_scan_programs_only_to_advertising_backends() {
    let program = scan_program(Operation::ReLU);
    let output = g0_ir::plugin::serve_with(&ScanEcho, &[], || Ok(program.clone())).unwrap();
    assert_eq!(output, program);
    // The body is checked against the profile before the backend sees it.
    let tanh = scan_program(Operation::Tanh);
    let error = g0_ir::plugin::serve_with(&ScanEcho, &[], || Ok(tanh)).unwrap_err();
    assert!(error.contains("Tanh"), "{error}");
    // Invalid programs fail in the core.
    let invalid = r#"{"runtime_version": 2, "name": "scan", "inputs": [], "outputs": [], "length": 1, "body": {}}"#;
    assert!(g0_ir::plugin::serve_with(&ScanEcho, &[], || Ok(invalid.into())).is_err());
    // Backends without runtime version 2 keep the default rejection.
    let echo = RuntimeEcho {
        operations: Operation::ALL.to_vec(),
    };
    let error = g0_ir::plugin::serve_with(&echo, &[], || Ok(program.clone())).unwrap_err();
    assert!(error.contains("runtime_version 2"), "{error}");
}

// verifies: REQ-RUST-011
#[test]
fn no_optimize_reaches_the_builtin_backend() {
    // A dead ReLU: the optimizer removes it, --no-optimize keeps it.
    let mut graph = linear(1);
    let input = graph.inputs[0];
    graph.relu("dangling", input).unwrap();
    let graph_json = json::to_json(&graph);
    let emit = |args: &[&str]| {
        let args = args.iter().map(|arg| arg.to_string()).collect::<Vec<_>>();
        g0_ir::cli::run_args(&args, &[], |_| Ok(graph_json.clone())).unwrap()
    };

    assert!(!emit(&["rust", "g.json"]).contains("dangling"));
    assert!(emit(&["rust", "g.json", "--no-optimize"]).contains("dangling"));
}

#[cfg(unix)]
// verifies: REQ-PLG-006
#[test]
fn file_output_checks_every_path_before_writing() {
    let root = std::env::temp_dir().join(format!("g0-ir-output-{}", std::process::id()));
    let out = root.join("out");
    let outside = root.join("other");
    fs::create_dir_all(&out).unwrap();
    fs::create_dir_all(&outside).unwrap();
    std::os::unix::fs::symlink(&outside, out.join("redirect")).unwrap();
    for path in ["", "/absolute.txt", "../outside.txt", "redirect/target.txt"] {
        let result = run(
            &[&Files { path }],
            &["files", "g.json", "--out", out.to_str().unwrap()],
        );
        assert!(result.unwrap_err().contains("outside the output directory"));
        assert!(!out.join("nodes").exists());
    }
    assert!(!outside.join("target.txt").exists());
    std::os::unix::fs::symlink(&out, out.join("inside")).unwrap();
    let files = Files {
        path: "inside/target.txt",
    };
    run(
        &[&files],
        &["files", "g.json", "--out", out.to_str().unwrap()],
    )
    .unwrap();
    assert!(out.join("target.txt").is_file());
    fs::remove_dir_all(root).unwrap();
}
