//! External backends and frontends as separate programs: the `g0-ir`
//! binary finds `g0-ir-<name>` on `PATH`, asks for its capabilities, checks
//! the graph, and pipes canonical JSON to it.
#![cfg(unix)]

use std::fs;
use std::os::unix::fs::PermissionsExt;
use std::path::PathBuf;
use std::process::{Command, Output};

use g0_ir::serialization::json;
use g0_ir::{Capabilities, DType, Graph, Operation, TensorType};

fn g0_ir_binary() -> PathBuf {
    // Cargo names the binary at compile time; Bazel passes it at run time.
    std::env::var_os("G0_IR_BIN")
        .map(PathBuf::from)
        .or_else(|| option_env!("CARGO_BIN_EXE_g0-ir").map(PathBuf::from))
        .expect("G0_IR_BIN or CARGO_BIN_EXE_g0-ir")
        .canonicalize()
        .unwrap()
}

struct PluginDir(PathBuf);

impl PluginDir {
    fn new(name: &str) -> Self {
        let directory =
            std::env::temp_dir().join(format!("g0-ir-plugins-{name}-{}", std::process::id()));
        let _ = fs::remove_dir_all(&directory);
        fs::create_dir_all(&directory).unwrap();
        Self(directory)
    }

    fn script(&self, name: &str, body: &str) {
        let path = self.0.join(name);
        fs::write(&path, format!("#!/bin/sh\n{body}")).unwrap();
        fs::set_permissions(&path, fs::Permissions::from_mode(0o755)).unwrap();
    }

    fn file(&self, name: &str, contents: &str) -> PathBuf {
        let path = self.0.join(name);
        fs::write(&path, contents).unwrap();
        path
    }

    fn g0_ir(&self, args: &[&str]) -> Output {
        let path = std::env::join_paths(
            [self.0.clone()]
                .into_iter()
                .chain(std::env::split_paths(&std::env::var_os("PATH").unwrap())),
        )
        .unwrap();
        Command::new(g0_ir_binary())
            .args(args)
            .env("PATH", path)
            .output()
            .unwrap()
    }

    fn runs(&self) -> usize {
        fs::read_to_string(self.0.join("runs"))
            .map(|runs| runs.lines().count())
            .unwrap_or(0)
    }
}

impl Drop for PluginDir {
    fn drop(&mut self) {
        let _ = fs::remove_dir_all(&self.0);
    }
}

fn stdout(output: &Output) -> String {
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
    String::from_utf8(output.stdout.clone()).unwrap()
}

fn stderr(output: &Output) -> String {
    assert_eq!(output.status.code(), Some(1));
    assert!(output.stdout.is_empty());
    String::from_utf8(output.stderr.clone()).unwrap()
}

/// `g0-ir-echo`: prints its arguments, then the graph it received.
const ECHO: &str = r#"test "$G0_IR_PLUGIN_PROTOCOL" = 1 || { echo "no protocol" >&2; exit 3; }
here=$(dirname "$0")
if [ "$1" = "--capabilities" ]; then cat "$here/echo.profile.json"; exit 0; fi
echo run >> "$here/runs"
echo "args:$*"
cat
"#;

fn echo_capabilities() -> Capabilities {
    Capabilities::new("echo")
        .with_opset_versions([1, 2, 3, 4])
        .with_operations([
            Operation::Input,
            Operation::Constant,
            Operation::MatMul,
            Operation::Add,
            Operation::ReLU,
            Operation::Softmax,
        ])
        .with_dtypes([DType::Float32])
}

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

fn mlp() -> (String, Graph) {
    let path = root().join("tests/fixtures/execution_mlp.g0-ir.json");
    let text = fs::read_to_string(path).unwrap();
    let graph = json::from_json(&text).unwrap();
    (text, graph)
}

// verifies: REQ-PLG-003
#[test]
fn an_external_backend_gets_the_checked_optimized_graph_on_stdin() {
    let plugins = PluginDir::new("echo");
    plugins.script("g0-ir-echo", ECHO);
    plugins.file("echo.profile.json", &echo_capabilities().to_profile_json());
    let (_, mut graph) = mlp();
    graph.relu("dead", graph.inputs[0]).unwrap();
    let input = plugins.file("graph.json", &json::to_json(&graph));
    let input = input.to_str().unwrap();

    let output = stdout(&plugins.g0_ir(&[
        "echo",
        input,
        "--weights",
        "w",
        "--out",
        "dir",
        "--",
        "-x",
        "y",
    ]));
    let (args, received) = output.split_once('\n').unwrap();
    assert_eq!(args, "args:--weights w --out dir -- -x y");
    assert_eq!(received, json::to_json(&g0_ir::optimize(&graph).unwrap()));

    let output = stdout(&plugins.g0_ir(&["echo", input, "--no-optimize"]));
    assert_eq!(
        output,
        format!("args:--no-optimize\n{}", json::to_json(&graph))
    );
    assert_eq!(plugins.runs(), 2);

    let profile = stdout(&plugins.g0_ir(&["capabilities", "echo"]));
    assert_eq!(profile, echo_capabilities().to_profile_json());
    graph.exp("unsupported_dead", graph.inputs[0]).unwrap();
    plugins.file("graph.json", &json::to_json(&graph));
    stdout(&plugins.g0_ir(&["echo", input]));
    assert!(
        stderr(&plugins.g0_ir(&["echo", input, "--no-optimize"])).contains("does not support Exp")
    );
    assert_eq!(plugins.runs(), 3);
}

// verifies: REQ-PLG-002
#[test]
fn g0_ir_rejects_a_graph_before_running_a_backend_that_cannot_take_it() {
    let plugins = PluginDir::new("reject");
    plugins.script("g0-ir-echo", ECHO);
    let mut capabilities = echo_capabilities();
    capabilities
        .operations
        .retain(|operation| *operation != Operation::Softmax);
    plugins.file("echo.profile.json", &capabilities.to_profile_json());
    let (text, _) = mlp();
    let input = plugins.file("graph.json", &text);

    let error = stderr(&plugins.g0_ir(&["echo", input.to_str().unwrap()]));
    assert!(
        error.contains("echo backend does not support Softmax at node n"),
        "{error}"
    );
    assert_eq!(plugins.runs(), 0);

    let mut old_reader = echo_capabilities();
    old_reader.format_versions = vec![3];
    plugins.file("echo.profile.json", &old_reader.to_profile_json());
    let error = stderr(&plugins.g0_ir(&["echo", input.to_str().unwrap()]));
    assert!(
        error.contains("reads G0-IR JSON format_version [3]"),
        "{error}"
    );
    assert_eq!(plugins.runs(), 0);

    plugins.file("echo.profile.json", "{\"profile_version\": 1}");
    let error = stderr(&plugins.g0_ir(&["echo", input.to_str().unwrap()]));
    assert!(
        error.contains("--capabilities: JSON schema error"),
        "{error}"
    );
    plugins.script("g0-ir-echo", "printf '\\377'");
    assert!(stderr(&plugins.g0_ir(&["echo", input.to_str().unwrap()])).contains("not UTF-8"));
    plugins.script("g0-ir-echo", "exit 4");
    assert!(stderr(&plugins.g0_ir(&["echo", input.to_str().unwrap()])).contains("exit status: 4"));
    assert_eq!(plugins.runs(), 0);
}

// verifies: REQ-CLI-001
// verifies: REQ-PLG-004
#[test]
fn a_failing_or_missing_backend_fails_g0_ir() {
    let plugins = PluginDir::new("fail");
    plugins.script(
        "g0-ir-fail",
        &format!(
            "if [ \"$1\" = --capabilities ]; then cat <<'EOF'\n{}EOF\nexit 0; fi\necho broken >&2\nexit 7\n",
            echo_capabilities().to_profile_json()
        ),
    );
    let (text, _) = mlp();
    let input = plugins.file("graph.json", &text);
    let output = plugins.g0_ir(&["fail", input.to_str().unwrap()]);
    assert_eq!(output.status.code(), Some(1));
    let error = stderr(&output);
    assert!(error.contains("broken"), "{error}");
    assert!(error.contains("g0-ir-fail: exit status: 7"), "{error}");

    let error = stderr(&plugins.g0_ir(&["nope", input.to_str().unwrap()]));
    assert!(error.starts_with("unknown command `nope`"), "{error}");
    assert!(error.contains("`g0-ir-nope`"), "{error}");
}

// verifies: REQ-PLG-001
// verifies: REQ-PLG-004
#[test]
fn an_external_frontend_is_canonicalized_and_validated() {
    let plugins = PluginDir::new("import");
    plugins.script(
        "g0-ir-import-demo",
        "test \"$G0_IR_PLUGIN_PROTOCOL\" = 1 || exit 3\ncat \"$1\"\n",
    );
    let mut graph = Graph::new("imported");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let output = graph.relu("output", input).unwrap();
    graph.set_output(output).unwrap();
    let pretty = json::to_json(&graph).replace(",", ",\n  ");
    let source = plugins.file("model.txt", &pretty);

    let imported = stdout(&plugins.g0_ir(&["import", "demo", source.to_str().unwrap()]));
    assert_eq!(imported, json::to_json(&graph));

    let broken = plugins.file("broken.txt", &pretty.replace("\"ReLU\"", "\"Bogus\""));
    let error = stderr(&plugins.g0_ir(&["import", "demo", broken.to_str().unwrap()]));
    assert!(error.contains("unknown operation `Bogus`"), "{error}");
    graph.values[output.0].tensor.shape = vec![3];
    let invalid = json::to_json(&graph);
    json::from_json(&invalid).unwrap().validate().unwrap_err();
    let source = plugins.file("invalid.txt", &invalid);
    assert!(stderr(&plugins.g0_ir(&["import", "demo", source.to_str().unwrap()])).contains("ReLU"));
    let template = pretty.replacen('{', r#"{"dimensions":["N"],"#, 1);
    let source = plugins.file("template.txt", &template);
    assert_eq!(
        stdout(&plugins.g0_ir(&["import", "demo", source.to_str().unwrap()])),
        template
    );
    plugins.script("g0-ir-import-demo", "echo failed >&2\nexit 5");
    let error = stderr(&plugins.g0_ir(&["import", "demo"]));
    assert!(error.contains("failed") && error.contains("exit status: 5"));
    assert!(stderr(&plugins.g0_ir(&["import", "missing-frontend"]))
        .contains("g0-ir-import-missing-frontend"));
}

/// The example backend served over the protocol. Cargo builds examples for
/// `cargo test`; Bazel passes the binary in `G0_IR_EXAMPLE_BACKEND`.
// verifies: REQ-PLG-005
// verifies: REQ-DYN-004
#[test]
fn the_example_backend_runs_as_a_plugin() {
    let example = std::env::var_os("G0_IR_EXAMPLE_BACKEND")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            g0_ir_binary()
                .parent()
                .unwrap()
                .join("examples/external_backend")
        });
    if !example.is_file() {
        eprintln!(
            "skipped: {} not built (run `cargo test` without --test)",
            example.display()
        );
        return;
    }
    let plugins = PluginDir::new("example");
    fs::copy(&example, plugins.0.join("g0-ir-mermaid")).unwrap();
    let (text, _) = mlp();
    let input = plugins.file("graph.json", &text);
    let chart = stdout(&plugins.g0_ir(&["mermaid", input.to_str().unwrap(), "--", "--left-right"]));
    assert!(chart.starts_with("flowchart LR\n"), "{chart}");
    assert!(chart.contains("[\"output: Softmax\"]"), "{chart}");
    let standalone = Command::new(&example)
        .env_remove(g0_ir::plugin::PROTOCOL_ENV)
        .args(["mermaid", input.to_str().unwrap(), "--", "--left-right"])
        .output()
        .unwrap();
    assert_eq!(stdout(&standalone), chart);
    let wrong = Command::new(&example)
        .env(g0_ir::plugin::PROTOCOL_ENV, "2")
        .arg("--capabilities")
        .output()
        .unwrap();
    assert!(stderr(&wrong).contains("unsupported G0_IR_PLUGIN_PROTOCOL=2"));
    let profile = stdout(&plugins.g0_ir(&["capabilities", "mermaid"]));
    assert_eq!(
        Capabilities::from_profile_json(&profile).unwrap().backend,
        "mermaid"
    );
}

// verifies: REQ-CLI-001
// verifies: REQ-CLI-002
// verifies: REQ-CLI-003
#[test]
fn cli_commands_separate_results_and_diagnostics() {
    let dir = PluginDir::new("commands");
    let help = stdout(&dir.g0_ir(&["help"]));
    assert!(help.starts_with("usage: g0-ir"));
    for alias in ["-h", "--help"] {
        assert_eq!(stdout(&dir.g0_ir(&[alias])), help);
    }
    assert_eq!(stderr(&dir.g0_ir(&[])).trim_end(), help.trim_end());
    let (_, mut graph) = mlp();
    graph.relu("dead", graph.inputs[0]).unwrap();
    let canonical = json::to_json(&graph);
    let path = dir.file("model.json", &format!(" {canonical}\n"));
    let file = path.to_str().unwrap();
    let checked = dir.g0_ir(&["check", file]);
    assert!(checked.stderr.is_empty());
    assert_eq!(stdout(&checked), "ok\n");
    assert_eq!(stdout(&dir.g0_ir(&["json", file])), canonical);
    assert_eq!(
        stdout(&dir.g0_ir(&["dot", file])),
        g0_ir::emitters::dot::to_dot(&graph)
    );
    assert_eq!(
        stdout(&dir.g0_ir(&["optimize", file])),
        json::to_json(&g0_ir::optimize(&graph).unwrap())
    );
    assert_eq!(
        stdout(&dir.g0_ir(&["capabilities", "rust"])),
        g0_ir::backends::rust::capabilities().to_profile_json()
    );
    assert!(!stdout(&dir.g0_ir(&["rust", file])).contains("let dead"));
    assert!(stdout(&dir.g0_ir(&["rust", file, "--no-optimize"])).contains("let dead"));
    for args in [
        vec!["--weights", "a", "--weights", "b"],
        vec!["--out", "a", "--out", "b"],
        vec!["--no-optimize", "--no-optimize"],
        vec!["--dim", "N=2", "--dim", "N=3"],
        vec!["--weights"],
        vec!["--out"],
        vec!["--dim"],
        vec!["--input", "x=0"],
        vec!["--", "bad"],
    ] {
        let mut command = vec!["rust", file];
        command.extend(args);
        assert!(!stderr(&dir.g0_ir(&command)).is_empty());
    }
    for (bad, reason) in [("{", "JSON parse error"), ("{}", "JSON schema error")] {
        dir.file("model.json", bad);
        let error = stderr(&dir.g0_ir(&["check", file]));
        assert!(
            error.starts_with(&format!("check {file}: {reason}")),
            "{error}"
        );
    }
}

// verifies: REQ-CLI-004
#[test]
fn cli_specializes_and_runs_typed_inputs() {
    let dir = PluginDir::new("typed");
    let mut graph = Graph::new("typed");
    for (name, dtype) in [
        ("i", DType::Int32),
        ("flag", DType::Bool),
        ("x", DType::Float64),
    ] {
        let id = graph.input(name, TensorType::new(dtype, [2])).unwrap();
        graph.set_output(id).unwrap();
    }
    let template = json::to_json(&graph)
        .replacen('{', r#"{"dimensions":["N"],"#, 1)
        .replace(r#""shape":[2]"#, r#""shape":["N"]"#);
    let file = dir.file("typed.json", &template);
    let run = |extra: &[&str]| {
        let mut args = vec!["run", file.to_str().unwrap(), "--dim", "N=2"];
        args.extend_from_slice(extra);
        dir.g0_ir(&args)
    };
    assert_eq!(
        stdout(&run(&["--input", "i=-1,2", "--input", "1=true,0"])),
        "i (int32 [2]): [-1, 2]\nflag (bool [2]): [true, false]\nx (float64 [2]): [0, 0]\n"
    );
    for value in ["i=2147483648,0", "flag=yes,0", "x=1", "unknown=1", "i"] {
        assert!(!stderr(&run(&["--input", value])).is_empty());
    }
}

// verifies: REQ-CLI-005
// verifies: REQ-PLG-003
#[test]
fn cli_resolves_packages_before_backend_handoff() {
    let dir = PluginDir::new("weights");
    let mut pkg = g0_ir::WeightPackageBuilder::new();
    pkg.add(
        "w",
        g0_ir::WeightStorageDType::Float32,
        1,
        1.5f32.to_le_bytes(),
    )
    .unwrap();
    let path = dir.0.join("weights.girw");
    let mut data = pkg.write_to(&path).unwrap().remove(0);
    data.package = "weights.girw".into();
    let mut graph = Graph::new("weights");
    let w = graph
        .constant_external("w", TensorType::new(DType::Float32, [1]), data)
        .unwrap();
    graph.set_output(w).unwrap();
    let doc = dir.file("graph.json", &json::to_json(&graph));
    let file = doc.to_str().unwrap();
    let weights = dir.0.to_str().unwrap();
    assert!(stdout(&dir.g0_ir(&["weights", path.to_str().unwrap()]))
        .contains("w  dtype=float32  elements=1"));
    assert_eq!(
        stdout(&dir.g0_ir(&["run", file])),
        "w (float32 [1]): [1.5]\n"
    );
    dir.script("g0-ir-echo", ECHO);
    dir.file("echo.profile.json", &echo_capabilities().to_profile_json());
    assert!(stderr(&dir.g0_ir(&["echo", file])).contains("external"));
    assert_eq!(dir.runs(), 0);
    let response = stdout(&dir.g0_ir(&["echo", file, "--weights", weights]));
    let (_, doc) = response.split_once('\n').unwrap();
    let received = json::from_json(doc).unwrap();
    assert_eq!(
        received.values[0].data,
        Some(g0_ir::TensorData::Float32(vec![1.5]))
    );
    dir.file("weights.girw", "broken");
    assert!(
        stderr(&dir.g0_ir(&["weights", path.to_str().unwrap()])).contains("invalid weight package")
    );
    let error = stderr(&dir.g0_ir(&["run", file, "--weights", weights]));
    assert!(
        error.starts_with(&format!("run {file}:")) && error.contains("invalid weight package"),
        "{error}"
    );
}

// verifies: REQ-PLG-003
#[test]
fn cli_preserves_quantized_references_supported_by_the_plugin() {
    use g0_ir::{
        LinearQuantization, QuantizationGranularity, QuantizationScheme, QuantizedStorageDType,
        TensorData, WeightStorageDType,
    };
    let plugin = PluginDir::new("quantized");
    plugin.script("g0-ir-echo", ECHO);
    let caps = echo_capabilities()
        .with_multiple_outputs(true)
        .with_quantization(true)
        .with_external_weights([WeightStorageDType::Int8]);
    plugin.file("echo.profile.json", &caps.to_profile_json());
    let mut pkg = g0_ir::WeightPackageBuilder::new();
    pkg.add("q", WeightStorageDType::Int8, 2, [2u8, 254])
        .unwrap();
    pkg.add("f", WeightStorageDType::Float32, 1, 1.5f32.to_le_bytes())
        .unwrap();
    let path = plugin.0.join("weights.girw");
    let references = pkg.write_to(&path).unwrap();
    let mut graph = Graph::new("mixed_weights");
    let q = graph
        .constant_external(
            "q",
            TensorType::new(DType::Float32, [2]).with_quantization_spec(LinearQuantization {
                storage_dtype: QuantizedStorageDType::Int8,
                scheme: QuantizationScheme::Symmetric,
                granularity: QuantizationGranularity::PerTensor,
                scales: vec![0.5],
                zero_points: None,
            }),
            references[0].clone(),
        )
        .unwrap();
    let f = graph
        .constant_external(
            "f",
            TensorType::new(DType::Float32, [1]),
            references[1].clone(),
        )
        .unwrap();
    graph.set_output(q).unwrap();
    graph.set_output(f).unwrap();
    let path_doc = plugin.file("graph.json", &json::to_json(&graph));
    let args = [
        "echo",
        path_doc.to_str().unwrap(),
        "--weights",
        plugin.0.to_str().unwrap(),
        "--no-optimize",
    ];
    let result = stdout(&plugin.g0_ir(&args));
    let (forwarded, document) = result.split_once('\n').unwrap();
    assert!(forwarded.contains("--weights"));
    let received = json::from_json(document).unwrap();
    assert_eq!(received.values[q.0].data, graph.values[q.0].data);
    assert_eq!(
        received.values[q.0].tensor.quantization,
        graph.values[q.0].tensor.quantization
    );
    assert_eq!(
        received.values[f.0].data,
        Some(TensorData::Float32(vec![1.5]))
    );
    fs::write(path, "broken").unwrap();
    assert!(stderr(&plugin.g0_ir(&args)).contains("invalid weight package"));
    assert_eq!(plugin.runs(), 1);
}

// verifies: REQ-PLG-002
#[test]
fn runtime_envelopes_reach_only_advertising_backends_whose_profile_accepts_them() {
    let plugins = PluginDir::new("runtime");
    plugins.script("g0-ir-echo", ECHO);
    let envelope = root().join("tests/fixtures/runtime-attention.json");
    let envelope = envelope.to_str().unwrap();
    let profile = |operations: &[Operation], runtime: bool| {
        let mut profile = Capabilities::new("echo")
            .with_opset_versions([5])
            .with_operations(operations.iter().cloned())
            .with_dtypes([DType::Float32]);
        if runtime {
            profile.runtime_versions = vec![1];
        }
        plugins.file("echo.profile.json", &profile.to_profile_json());
    };
    let all = [
        Operation::Input,
        Operation::Constant,
        Operation::Transpose,
        Operation::MatMul,
        Operation::Mul,
        Operation::Softmax,
    ];
    profile(&all, false);
    assert!(stderr(&plugins.g0_ir(&["echo", envelope])).contains("runtime_version 1"));
    // Operations are checked before the plugin runs.
    profile(&all[..2], true);
    assert!(stderr(&plugins.g0_ir(&["echo", envelope])).contains("Transpose"));
    assert_eq!(plugins.runs(), 0);
    profile(&all, true);
    let output = stdout(&plugins.g0_ir(&["echo", envelope]));
    assert_eq!(plugins.runs(), 1);
    assert!(output.ends_with(&fs::read_to_string(envelope).unwrap()));
}
