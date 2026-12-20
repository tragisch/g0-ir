//! Runs generated PyTorch modules and compares them with the reference
//! executor: every G0-IR operation, the nm_lib conformance corpus, a
//! training step, and the PyTorch text encoder back in PyTorch.
//!
//! The run needs the PyTorch environment in `plugins/pytorch/.venv`
//! (`uv sync --project plugins/pytorch`). Bazel can opt in via
//! G0_IR_BACKEND_ROOT.

use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

use g0_ir::conformance::{self, Corpus};
use g0_ir::serialization::json;
use g0_ir::{
    AttributeValue, DType, FileWeightResolver, Graph, Operation, ReferenceExecutor, TensorType,
    TensorValue, ValueId,
};
use g0_ir_pytorch as pytorch;

// clarifies: REQ-TORCH-001
#[test]
fn rejects_state_and_unsupported_operation_dtypes() {
    let mut graph = Graph::new("state");
    let x = graph.input("x", f32_tensor(&[1])).unwrap();
    graph.set_output(x).unwrap();
    graph.state.push(g0_ir::StatePair::new(0, 0));
    assert!(pytorch::emit(&graph).is_err());
    assert!(pytorch::emit_optimized(&graph).is_err());

    let mut graph = Graph::new("bool_relu");
    let x = graph.input("x", TensorType::new(DType::Bool, [1])).unwrap();
    let y = graph.relu("y", x).unwrap();
    graph.set_output(y).unwrap();
    assert!(matches!(
        pytorch::emit(&graph),
        Err(g0_ir::BackendError::UnsupportedDType { .. })
    ));

    let mut graph = Graph::new("bool_conv");
    let x = graph
        .input("x", TensorType::new(DType::Bool, [1, 1, 2, 2]))
        .unwrap();
    let w = graph
        .input("w", TensorType::new(DType::Bool, [1, 1, 1, 1]))
        .unwrap();
    let y = graph
        .conv2d("y", x, w, None, [1, 1], [0, 0, 0, 0], [1, 1], 1)
        .unwrap();
    graph.set_output(y).unwrap();
    assert!(matches!(
        pytorch::emit(&graph),
        Err(g0_ir::BackendError::UnsupportedDType { .. })
    ));
}

// clarifies: REQ-TORCH-002
#[test]
fn emits_safe_names_and_exact_integer_ranges() {
    let mut graph = Graph::new("none");
    let x = graph
        .constant_f32("class", f32_tensor(&[1]), vec![1.0])
        .unwrap();
    graph.set_output(x).unwrap();
    let code = pytorch::emit(&graph).unwrap();
    assert!(code.contains("class GraphNone(nn.Module):"));
    assert!(code.contains("self.c_class"));

    let mut graph = Graph::new("range");
    let x = graph.range("range", 0.0, 2.0, 1.0, DType::Int64).unwrap();
    graph.set_output(x).unwrap();
    let node = graph.values[x.0].producer.unwrap();
    graph.nodes[node.0]
        .attributes
        .insert("start".into(), AttributeValue::Int(i64::MAX - 2));
    graph.nodes[node.0]
        .attributes
        .insert("limit".into(), AttributeValue::Int(i64::MAX));
    let code = pytorch::emit(&graph).unwrap();
    assert!(code.contains("+ 9223372036854775805"));
    assert!(code.contains("torch.arange(2, dtype=torch.int64)"));
    if let Some(python) = python() {
        let script = format!(
            "__file__ = 'generated.py'\n{code}\nassert Model()().tolist() == [9223372036854775805, 9223372036854775806]\n"
        );
        let output = Command::new(python)
            .args(["-c", &script])
            .env("KMP_DUPLICATE_LIB_OK", "TRUE")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
    }
}

// clarifies: REQ-TORCH-002
#[test]
fn arbitrary_graph_and_value_names_produce_valid_python() {
    let mut graph = Graph::new("name\nraise Exception()\u{1}\"\\");
    let x = graph.input("input\u{1}\"\\", f32_tensor(&[1])).unwrap();
    let value = graph
        .constant_f32("class\u{1}\"\\", f32_tensor(&[1]), vec![1.0])
        .unwrap();
    let output = graph.add("sum", x, value).unwrap();
    graph.set_output(output).unwrap();
    let code = pytorch::emit_with_weights_dir(&graph, "dir\u{1}\"\\").unwrap();
    assert!(code.contains("\\u0001"));
    let output = Command::new("python3")
        .args(["-c", "import ast,sys; ast.parse(sys.argv[1])", &code])
        .output()
        .unwrap();
    assert!(
        output.status.success(),
        "{}",
        String::from_utf8_lossy(&output.stderr)
    );
}

fn workspace_root() -> PathBuf {
    if std::env::var_os("TEST_SRCDIR").is_some() {
        return std::env::var_os("G0_IR_BACKEND_ROOT")
            .map(PathBuf::from)
            .unwrap_or_else(|| PathBuf::from("."));
    }
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Reads the inputs, runs the module, writes the output as float32 (or as
/// the spec's `output_dtype`).
const RUNNER: &str = r#"
import importlib.util, json, sys
import torch

dtypes = {"float32": torch.float32, "int64": torch.int64, "bool": torch.bool,
          "bfloat16": torch.bfloat16, "float16": torch.float16, "float64": torch.float64}
for path in sys.argv[1:]:
    spec = json.load(open(path))
    module_spec = importlib.util.spec_from_file_location("generated", spec["module"])
    generated = importlib.util.module_from_spec(module_spec)
    module_spec.loader.exec_module(generated)
    model = generated.Model().eval()
    inputs = []
    for item in spec["inputs"]:
        data = bytearray(open(item["file"], "rb").read())
        stored = {"bool": torch.bool, "int64": torch.int64,
                  "float64": torch.float64}.get(item["dtype"], torch.float32)
        tensor = torch.frombuffer(data, dtype=stored).reshape(item["shape"]).clone()
        inputs.append(tensor.to(dtypes[item["dtype"]]))
    with torch.no_grad():
        output = model(*inputs)
    if spec.get("typed"):
        outputs = output if isinstance(output, tuple) else (output,)
        with open(spec["output"], "w") as metadata:
            for i, part in enumerate(outputs):
                if part.dtype in (torch.float16, torch.bfloat16):
                    part = part.float()
                print(str(part.dtype).split(".")[-1], *part.shape, file=metadata)
                part.contiguous().numpy().tofile(spec["output"] + str(i))
        continue
    output_dtype = dtypes[spec.get("output_dtype", "float32")]
    output.to(output_dtype).contiguous().numpy().tofile(spec["output"])
"#;

fn python() -> Option<PathBuf> {
    let python = workspace_root().join("plugins/pytorch/.venv/bin/python");
    python.exists().then_some(python)
}

fn scratch(name: &str) -> PathBuf {
    let dir = std::env::temp_dir()
        .join(format!("g0_ir_pytorch_backend_{}", std::process::id()))
        .join(name);
    let _ = fs::remove_dir_all(&dir);
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn tensor_bytes(value: &TensorValue) -> Vec<u8> {
    match value {
        TensorValue::F32(values) => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        TensorValue::F64(values) => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        TensorValue::I64(values) => values.iter().flat_map(|x| x.to_le_bytes()).collect(),
        TensorValue::Bool(values) => values.iter().map(|x| u8::from(*x)).collect(),
        other => panic!("no byte encoding for {other:?}"),
    }
}

/// Writes the module and inputs of one run into `dir` and returns the path
/// of its spec.
fn prepare_run(dir: &Path, code: &str, graph: &Graph, inputs: &[TensorValue]) -> PathBuf {
    let module = dir.join("module.py");
    fs::write(&module, code).unwrap();
    let mut items = Vec::new();
    for (index, (input, value)) in graph.inputs.iter().zip(inputs).enumerate() {
        let file = dir.join(format!("input{index}.bin"));
        fs::write(&file, tensor_bytes(value)).unwrap();
        let tensor = &graph.values[input.0].tensor;
        items.push(format!(
            "{{\"file\": {:?}, \"dtype\": {:?}, \"shape\": {:?}}}",
            file.to_string_lossy(),
            tensor.dtype.as_str(),
            tensor.shape
        ));
    }
    let spec = format!(
        "{{\"module\": {:?}, \"inputs\": [{}], \"output\": {:?}}}",
        module.to_string_lossy(),
        items.join(", "),
        dir.join("output.bin").to_string_lossy()
    );
    fs::write(dir.join("spec.json"), spec).unwrap();
    dir.join("spec.json")
}

/// Runs prepared modules in one Python process and returns their outputs.
fn execute_modules(python: &Path, dirs: &[PathBuf]) {
    // One runner per call: tests run in parallel, and a shared file could be
    // read while another test rewrites it.
    let runner = dirs[0].join("runner.py");
    fs::write(&runner, RUNNER).unwrap();
    let run = Command::new(python)
        .arg(&runner)
        .args(dirs.iter().map(|dir| dir.join("spec.json")))
        .env("KMP_DUPLICATE_LIB_OK", "TRUE")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

fn run_prepared(python: &Path, dirs: &[PathBuf]) -> Vec<Vec<f32>> {
    execute_modules(python, dirs);
    dirs.iter()
        .map(|dir| {
            fs::read(dir.join("output.bin"))
                .unwrap()
                .as_chunks::<4>()
                .0
                .iter()
                .map(|chunk| f32::from_le_bytes(*chunk))
                .collect()
        })
        .collect()
}

/// Runs `code` (a generated module) on `inputs` in PyTorch.
fn run_in_torch(
    python: &Path,
    dir: &Path,
    code: &str,
    graph: &Graph,
    inputs: &[TensorValue],
) -> Vec<f32> {
    prepare_run(dir, code, graph, inputs);
    run_prepared(python, &[dir.to_path_buf()]).remove(0)
}

fn assert_close(name: &str, actual: &[f32], expected: &[f32], tolerance: f32) {
    assert_eq!(actual.len(), expected.len(), "{name}: output length");
    for (index, (a, e)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (a - e).abs() <= tolerance * (1.0 + e.abs()),
            "{name}: output {index} is {a}, reference {e}"
        );
    }
}

/// Inputs of the right type: small floats, small integers, alternating bools.
fn sample_inputs(graph: &Graph) -> Vec<TensorValue> {
    graph
        .inputs
        .iter()
        .map(|id| {
            let tensor = &graph.values[id.0].tensor;
            let count: usize = tensor.shape.iter().product();
            match tensor.dtype {
                DType::Int64 | DType::Int32 => {
                    TensorValue::I64((0..count).map(|i| (i % 3) as i64).collect())
                }
                DType::Bool => TensorValue::Bool((0..count).map(|i| i % 3 == 1).collect()),
                _ => TensorValue::F32(
                    (0..count)
                        .map(|i| ((i * 7 + 3) % 13) as f32 * 0.25 - 1.5)
                        .collect(),
                ),
            }
        })
        .collect()
}

fn check(graph: Graph) {
    let Some(python) = python() else {
        eprintln!("skipping: plugins/pytorch/.venv is not available");
        return;
    };
    let inputs = sample_inputs(&graph);
    let expected = ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(&inputs)
        .unwrap()
        .to_f32();
    let dir = scratch(&graph.name);
    let code = pytorch::emit(&graph).unwrap();
    let actual = run_in_torch(&python, &dir, &code, &graph, &inputs);
    assert_close(&graph.name, &actual, &expected, 1e-5);
}

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn constant(graph: &mut Graph, name: &str, shape: &[usize]) -> ValueId {
    let count: usize = shape.iter().product();
    let data: Vec<f32> = (0..count)
        .map(|i| ((i * 5 + name.len()) % 11) as f32 * 0.1 - 0.5)
        .collect();
    graph.constant_f32(name, f32_tensor(shape), data).unwrap()
}

// clarifies: REQ-TORCH-002
#[test]
fn elementwise_and_reductions() {
    let mut g = Graph::new("elementwise");
    let x = g.input("x", f32_tensor(&[2, 3, 4])).unwrap();
    let b = constant(&mut g, "b", &[4]);
    let a = g.add("add", x, b).unwrap();
    let s = g.sub("sub", a, b).unwrap();
    let m = g.mul("mul", s, a).unwrap();
    let two = g.constant_f32("two", f32_tensor(&[1]), vec![2.0]).unwrap();
    let d = g.div("div", m, two).unwrap();
    let n = g.neg("neg", d).unwrap();
    let e = g.exp("exp", n).unwrap();
    let q = g.sqrt("sqrt", e).unwrap();
    let l = g.log("log", q).unwrap();
    let r = g.erf("erf", l).unwrap();
    let r = g.silu("silu", r).unwrap();
    let r = g.relu("relu", r).unwrap();
    let r = g.sigmoid("sigmoid", r).unwrap();
    let r = g.tanh("tanh", r).unwrap();
    let r = g.gelu("gelu", r).unwrap();
    let r = g.gelu_with_approximation("gelu_exact", r, "none").unwrap();
    let mean = g.reduce_mean("mean", r, vec![-1], true).unwrap();
    let sum = g.reduce_sum("sum", x, vec![1], true).unwrap();
    let max = g.reduce_max("max", x, vec![1, 2], false).unwrap();
    let max = g.reshape("max2", max, vec![2, 1, 1]).unwrap();
    let y = g.add("y1", mean, sum).unwrap();
    let y = g.add("y", y, max).unwrap();
    g.set_output(y).unwrap();
    check(g);
}

// clarifies: REQ-TORCH-002
#[test]
fn layout_operations() {
    let mut g = Graph::new("layout");
    let x = g.input("x", f32_tensor(&[2, 1, 6])).unwrap();
    let e = g.expand("expand", x, vec![2, 3, 6]).unwrap();
    let u = g.unsqueeze("unsqueeze", e, vec![0]).unwrap();
    let t = g.transpose("transpose", u, vec![0, 3, 2, 1]).unwrap();
    let s = g
        .slice(
            "reverse",
            t,
            vec![-1],
            vec![-7],
            Some(vec![1]),
            Some(vec![-2]),
        )
        .unwrap();
    let s = g
        .slice("stride", s, vec![0], vec![3], Some(vec![2]), Some(vec![2]))
        .unwrap();
    let q = g.squeeze("squeeze", s, vec![0]).unwrap();
    let c = constant(&mut g, "c", &[3, 1, 2]);
    let cat = g.concat("concat", vec![q, c], 1).unwrap();
    let p = g.pad("pad", cat, vec![0, 1, 2, 1, 0, 0], 0.5).unwrap();
    let r = g.reshape("reshape", p, vec![4, 16]).unwrap();
    let y = g.softmax_with_axis("softmax", r, 1).unwrap();
    g.set_output(y).unwrap();
    check(g);
}

// clarifies: REQ-TORCH-002
#[test]
fn convolution_pooling_and_normalization() {
    let mut g = Graph::new("cnn");
    let x = g.input("x", f32_tensor(&[2, 2, 7, 7])).unwrap();
    let w = constant(&mut g, "w", &[4, 1, 3, 3]);
    let b = constant(&mut g, "b", &[4]);
    let c = g
        .conv2d("conv", x, w, Some(b), [2, 1], [1, 0, 2, 1], [1, 2], 2)
        .unwrap();
    let scale = constant(&mut g, "bn_scale", &[4]);
    let bias = constant(&mut g, "bn_bias", &[4]);
    let mean = constant(&mut g, "bn_mean", &[4]);
    let variance = g
        .constant_f32("bn_var", f32_tensor(&[4]), vec![0.5, 1.0, 1.5, 2.0])
        .unwrap();
    let n = g
        .batch_norm2d("bn", c, scale, bias, mean, variance, 1e-3)
        .unwrap();
    let m = g
        .max_pool2d("maxpool", n, [2, 2], [1, 2], [1, 0, 0, 1])
        .unwrap();
    let a = g
        .average_pool2d("avgpool", m, [2, 2], [1, 1], [1, 1, 0, 0])
        .unwrap();
    let ai = g
        .average_pool2d("avgpool_pad", m, [2, 2], [1, 1], [1, 1, 0, 0])
        .unwrap();
    let producer = g.values[ai.0].producer.unwrap();
    g.nodes[producer.0]
        .attributes
        .insert("count_include_pad".to_string(), AttributeValue::Bool(true));
    let y = g.add("sum", a, ai).unwrap();
    let shape = g.values[y.0].tensor.shape.clone();
    let features = shape[1] * shape[2] * shape[3];
    let f = g.reshape("flatten", y, vec![2, features]).unwrap();
    let gamma = constant(&mut g, "ln_scale", &[features]);
    let l = g
        .layer_norm("ln", f, vec![features], 1e-5, Some(gamma), None)
        .unwrap();
    let r = g
        .rms_norm("rms", l, vec![features], 1e-6, Some(gamma))
        .unwrap();
    g.set_output(r).unwrap();
    check(g);
}

// clarifies: REQ-TORCH-002
#[test]
fn comparisons_logic_casts_and_masks() {
    let mut g = Graph::new("masks");
    let x = g.input("x", f32_tensor(&[2, 3, 4])).unwrap();
    let ids = g
        .input("ids", TensorType::new(DType::Int64, vec![2, 3]))
        .unwrap();
    let flags = g
        .input("flags", TensorType::new(DType::Bool, vec![2, 3, 4]))
        .unwrap();
    let zero = g.constant_f32("zero", f32_tensor(&[1]), vec![0.0]).unwrap();
    let lt = g.compare("lt", Operation::Less, x, zero).unwrap();
    let le = g.compare("le", Operation::LessOrEqual, x, zero).unwrap();
    let gt = g.compare("gt", Operation::Greater, x, zero).unwrap();
    let ge = g.compare("ge", Operation::GreaterOrEqual, x, zero).unwrap();
    let both = g.logical_and("and", lt, le).unwrap();
    let either = g.logical_or("or", gt, ge).unwrap();
    let any = g.logical_or("any", both, flags).unwrap();
    let none = g.logical_not("not", either).unwrap();
    let mask = g.logical_and("mask", any, none).unwrap();
    let fill = g.constant_f32("fill", f32_tensor(&[]), vec![-1e4]).unwrap();
    let masked = g.where_select("where", mask, fill, x).unwrap();
    let soft = g
        .masked_softmax("masked_softmax", masked, -1, -1e4)
        .unwrap();
    // Integer path: positions from Range, compared with the ids.
    let positions = g.range("positions", 0.0, 3.0, 1.0, DType::Int64).unwrap();
    let same = g.compare("same", Operation::Equal, ids, positions).unwrap();
    let same = g.cast("same_f", same, DType::Float32).unwrap();
    let same = g.unsqueeze("same_3d", same, vec![2]).unwrap();
    let steps = g.range("steps", 0.5, 2.5, 0.5, DType::Float32).unwrap();
    let truncated = g.cast("truncated", steps, DType::Int64).unwrap();
    let truncated = g.cast("truncated_f", truncated, DType::Float32).unwrap();
    let y = g.add("y1", soft, same).unwrap();
    let y = g.add("y", y, truncated).unwrap();
    g.set_output(y).unwrap();
    check(g);
}

// clarifies: REQ-TORCH-002
#[test]
fn embeddings_with_negative_indices() {
    let mut g = Graph::new("embedding");
    let ids = g
        .input("ids", TensorType::new(DType::Int64, vec![2, 3]))
        .unwrap();
    let table = constant(&mut g, "table", &[5, 4]);
    let e = g.gather("embed", table, ids, 0).unwrap();
    let w = constant(&mut g, "proj", &[4, 2]);
    let y = g.matmul("matmul", e, w).unwrap();
    let cols = g.gather("cols", table, ids, 1).unwrap();
    let cols = g
        .reduce_sum("cols_sum", cols, vec![0, 1, 2], false)
        .unwrap();
    let y = g.add("y", y, cols).unwrap();
    g.set_output(y).unwrap();
    let Some(python) = python() else {
        eprintln!("skipping: plugins/pytorch/.venv is not available");
        return;
    };
    let inputs = vec![TensorValue::I64(vec![0, -1, 2, 1, -2, 3])];
    let expected = ReferenceExecutor::new(g.clone())
        .unwrap()
        .execute_typed_positional(&inputs)
        .unwrap()
        .to_f32();
    let code = pytorch::emit(&g).unwrap();
    let actual = run_in_torch(&python, &scratch("embedding"), &code, &g, &inputs);
    assert_close("embedding", &actual, &expected, 1e-5);
}

/// The corpus G0-IR generates (`tests/conformance_corpus.rs`). Bazel runs
/// tests from the runfiles root, where the corpus sits at its workspace path.
fn corpus_directory() -> PathBuf {
    if std::env::var_os("TEST_SRCDIR").is_some() {
        PathBuf::from("crates/g0-ir/tests/fixtures/conformance")
    } else {
        workspace_root().join("crates/g0-ir/tests/fixtures/conformance")
    }
}

/// Among stateless cases only packed weights are rejected. Keep the original
/// Mantra test identity and check both stateful rejections in the same inventory.
// verifies: REQ-TORCH-001
#[test]
fn pytorch_rejects_only_packed_weights() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let reports = corpus.check_backend(&pytorch::PyTorchBackend).unwrap();
    assert_eq!(
        reports
            .iter()
            .filter(|r| r.verdict != conformance::Verdict::Accepted)
            .map(|r| r.name.as_str())
            .collect::<Vec<_>>(),
        ["delay_one", "delay_three", "packed_int8"],
        "{reports:?}"
    );
}

// verifies: REQ-TORCH-004
// verifies: REQ-TORCH-005
#[test]
fn import_builtin_and_symbolic_script() {
    let Some(python) = python() else {
        assert!(std::env::var_os("G0_IR_REQUIRE_BACKENDS").is_none());
        eprintln!("skipping: plugins/pytorch/.venv is not available");
        return;
    };
    let dir = scratch("import");
    let export = |args: &[&str]| {
        let output = Command::new(&python)
            .arg(workspace_root().join("plugins/pytorch/export.py"))
            .args(["-o", "-"])
            .args(args)
            .current_dir(&dir)
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        String::from_utf8(output.stdout).unwrap()
    };
    let builtin = export(&["--builtin", "tinymodel", "--inline-weights"]);
    let graph = json::from_json(&builtin).unwrap();
    graph.validate().unwrap();
    assert!(graph
        .nodes
        .iter()
        .any(|n| n.operation == Operation::Softmax));
    assert!(!builtin.contains("\"external\""));

    fs::write(
        dir.join("model.py"),
        r#"import torch
model = torch.nn.Linear(64, 64)
torch.nn.init.ones_(model.weight)
torch.nn.init.zeros_(model.bias)
example_inputs = (torch.ones(2, 64),)
"#,
    )
    .unwrap();
    let doc = export(&["--model-script", "model.py", "--dynamic-dim", "B=0:0"]);
    assert_eq!(json::declared_dimensions(&doc).unwrap(), ["B"]);
    let graph = json::from_json_with_dimensions(&doc, &[("B".into(), 5)].into()).unwrap();
    assert_eq!(
        graph
            .values
            .iter()
            .filter(|v| matches!(v.data, Some(g0_ir::TensorData::External(_))))
            .count(),
        1
    );
    let name = graph.values[graph.inputs[0].0].name.clone().unwrap();
    let executor =
        ReferenceExecutor::new_with_resolver(graph, FileWeightResolver::new(dir)).unwrap();
    assert_eq!(
        executor.execute(&[(&name, &[1.; 320])]).unwrap(),
        vec![64.; 320]
    );
}

/// Every corpus case with expected output, including bf16/f16 graphs
/// (weights from `.girw` packages), runs in PyTorch and meets the corpus's
/// expected output within the case's tolerance.
// verifies: REQ-TORCH-002
#[test]
fn conformance_corpus_runs_in_pytorch() {
    let Some(python) = python() else {
        assert!(
            std::env::var_os("G0_IR_REQUIRE_BACKENDS").is_none(),
            "PyTorch environment required"
        );
        eprintln!("skipping: plugins/pytorch/.venv is not available");
        return;
    };
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let weights = corpus.directory().to_string_lossy().into_owned();
    let mut runs = Vec::new();
    let reports = corpus.check_backend(&pytorch::PyTorchBackend).unwrap();
    let accepted = conformance::accepted(&reports);
    for name in &accepted {
        let case = corpus.case(name).unwrap();
        let graph = &case.graph;
        // The corpus names its inputs; the module takes them in graph order.
        let inputs = graph
            .inputs
            .iter()
            .map(|input| {
                let name = graph.values[input.0].name.as_deref().unwrap();
                case.inputs
                    .iter()
                    .find(|(input_name, _)| input_name == name)
                    .unwrap_or_else(|| panic!("{}: no data for input {name}", case.name))
                    .1
                    .clone()
            })
            .collect::<Vec<_>>();
        let code = pytorch::emit_with_weights_dir(graph, &weights).unwrap();
        let dir = scratch(&case.name);
        let spec = prepare_run(&dir, &code, graph, &inputs);
        let text = fs::read_to_string(&spec).unwrap();
        fs::write(spec, text.replacen('{', "{\"typed\":true,", 1)).unwrap();
        runs.push((case, dir));
    }
    let dirs: Vec<PathBuf> = runs.iter().map(|(_, dir)| dir.clone()).collect();
    execute_modules(&python, &dirs);
    for (case, dir) in &runs {
        let mut outputs = Vec::new();
        for (i, line) in fs::read_to_string(dir.join("output.bin"))
            .unwrap()
            .lines()
            .enumerate()
        {
            let mut fields = line.split_whitespace();
            let dtype = fields.next().unwrap();
            let shape = fields.map(|n| n.parse().unwrap()).collect();
            let data = fs::read(dir.join(format!("output.bin{i}"))).unwrap();
            outputs.push((shape, conformance::decode(dtype, &data).unwrap()));
        }
        case.compare_typed("pytorch", &outputs, 0.).unwrap();
    }
    assert_eq!(runs.len(), 37);
    assert_eq!(runs.len(), accepted.len());
}

/// Weights become parameters, masks and scales buffers; a training step
/// lowers the loss.
// verifies: REQ-TORCH-003
#[test]
fn modules_train_their_weights() {
    let Some(python) = python() else {
        eprintln!("skipping: plugins/pytorch/.venv is not available");
        return;
    };
    let mut g = Graph::new("trainable");
    let x = g.input("x", f32_tensor(&[4, 3])).unwrap();
    let w = constant(&mut g, "fc.weight", &[2, 3]);
    let b = constant(&mut g, "fc.bias", &[2]);
    let wt = g.transpose("fc.weight.t", w, vec![1, 0]).unwrap();
    let y = g.matmul("fc", x, wt).unwrap();
    let y = g.add("fc.out", y, b).unwrap();
    let scale = g
        .constant_f32("scale", f32_tensor(&[1]), vec![0.5])
        .unwrap();
    let y = g.mul("scaled", y, scale).unwrap();
    g.set_output(y).unwrap();
    let dir = scratch("trainable");
    fs::write(dir.join("module.py"), pytorch::emit(&g).unwrap()).unwrap();
    let script = r#"
import importlib.util, sys, torch
spec = importlib.util.spec_from_file_location("generated", sys.argv[1])
generated = importlib.util.module_from_spec(spec); spec.loader.exec_module(generated)
model = generated.Model()
names = sorted(name for name, _ in model.named_parameters())
assert names == ["fc_bias", "fc_weight"], names
assert [name for name, _ in model.named_buffers()] == ["scale"]
x = torch.randn(4, 3, generator=torch.Generator().manual_seed(0))
target = torch.ones(4, 2)
optimizer = torch.optim.SGD(model.parameters(), lr=0.1)
losses = []
for _ in range(5):
    optimizer.zero_grad()
    loss = ((model(x) - target) ** 2).mean()
    loss.backward()
    optimizer.step()
    losses.append(loss.item())
assert losses[-1] < losses[0], losses
print("ok")
"#;
    fs::write(dir.join("train.py"), script).unwrap();
    let run = Command::new(&python)
        .arg(dir.join("train.py"))
        .arg(dir.join("module.py"))
        .env("KMP_DUPLICATE_LIB_OK", "TRUE")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

/// The PyTorch text encoder exported to G0-IR comes back to PyTorch with
/// the same logits as the reference executor and the same parameters as the
/// original model.
// verifies: REQ-TORCH-002
// verifies: REQ-TORCH-003
#[test]
fn text_encoder_round_trips_to_pytorch() {
    let Some(python) = python() else {
        eprintln!("skipping: plugins/pytorch/.venv is not available");
        return;
    };
    let example = workspace_root().join("examples/pytorch_transformer");
    let graph =
        json::from_json(&fs::read_to_string(example.join("text_encoder.g0-ir.json")).unwrap())
            .unwrap();
    let mut ids: Vec<i64> = (0..32).map(|i| 1 + (i * 37 % 999) as i64).collect();
    let padding: Vec<bool> = (0..32).map(|i| i >= 27).collect();
    for (id, pad) in ids.iter_mut().zip(&padding) {
        if *pad {
            *id = 0;
        }
    }
    let inputs = vec![TensorValue::I64(ids), TensorValue::Bool(padding)];
    let expected =
        ReferenceExecutor::new_with_resolver(graph.clone(), FileWeightResolver::new(&example))
            .unwrap()
            .execute_typed_positional(&inputs)
            .unwrap()
            .to_f32();
    let code = pytorch::emit_with_weights_dir(&graph, &example.to_string_lossy()).unwrap();
    let dir = scratch("text_encoder");
    let actual = run_in_torch(&python, &dir, &code, &graph, &inputs);
    assert_close("text_encoder", &actual, &expected, 1e-5);

    let script = r#"
import importlib.util, sys, torch
sys.path.insert(0, sys.argv[2])
from encoder_model import model as original
spec = importlib.util.spec_from_file_location("generated", sys.argv[1])
generated = importlib.util.module_from_spec(spec); spec.loader.exec_module(generated)
model = generated.Model()
count = lambda m: sum(p.numel() for p in m.parameters())
assert count(model) == count(original), (count(model), count(original))
print("ok")
"#;
    fs::write(dir.join("params.py"), script).unwrap();
    let run = Command::new(&python)
        .arg(dir.join("params.py"))
        .arg(dir.join("module.py"))
        .arg(&example)
        .env("KMP_DUPLICATE_LIB_OK", "TRUE")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
}

// verifies: REQ-TORCH-001
#[test]
fn quantized_graphs_are_rejected() {
    let mut g = Graph::new("plain");
    let x = g.input("x", f32_tensor(&[1, 2])).unwrap();
    let y = g.relu("y", x).unwrap();
    g.set_output(y).unwrap();
    assert!(pytorch::emit(&g)
        .unwrap()
        .contains("class Plain(nn.Module):"));
    g.values[x.0].tensor.quantization = Some(g0_ir::Quantization::Legacy("int8".to_string()));
    assert!(pytorch::validate(&g).is_err());
}

// clarifies: REQ-TORCH-002
#[test]
fn opset5_operations() {
    let mut g = Graph::new("opset5");
    let x = g.input("x", f32_tensor(&[2, 3, 4])).unwrap();
    let b = constant(&mut g, "b", &[4]);
    let a = g.abs("abs", x).unwrap();
    let s = g.sin("sin", a).unwrap();
    let c = g.cos("cos", x).unwrap();
    let exponent = g
        .constant_f32("exponent", f32_tensor(&[1]), vec![1.5])
        .unwrap();
    let p = g.pow("pow", a, exponent).unwrap();
    let lo = g.min("min", s, b).unwrap();
    let hi = g.max("max", c, b).unwrap();
    let y = g.add("sum1", lo, hi).unwrap();
    let y = g.add("sum2", y, p).unwrap();
    let y = g.clip("clip", y, Some(-0.75), Some(1.25)).unwrap();
    let y = g.clip("clip_low", y, Some(-0.5), None).unwrap();
    let reduced = g.reduce_min("rmin", y, vec![1], false).unwrap();
    let index = g.argmax("argmax", x, 1, false).unwrap();
    let index = g.cast("index_f32", index, DType::Float32).unwrap();
    let out = g.add("out", reduced, index).unwrap();
    g.set_output(out).unwrap();
    check(g);
}

/// A float64 graph runs in double precision in PyTorch too: `1 + 1e-12`
/// survives, and the result matches the reference executor to 1e-13.
// clarifies: REQ-TORCH-002
#[test]
fn float64_graphs_run_in_double_precision() {
    let Some(python) = python() else {
        eprintln!("skipping: plugins/pytorch/.venv is not available");
        return;
    };
    let f64_tensor = |shape: &[usize]| TensorType::new(DType::Float64, shape.to_vec());
    let mut g = Graph::new("float64_precision");
    let x = g.input("x", f64_tensor(&[2, 3])).unwrap();
    let w = g
        .constant_f64(
            "w",
            f64_tensor(&[3, 3]),
            (0..9).map(|i| (i as f64 - 4.0) / 7.0).collect::<Vec<_>>(),
        )
        .unwrap();
    let tiny = g
        .constant_f64("tiny", f64_tensor(&[1]), vec![1e-12])
        .unwrap();
    let mm = g.matmul("mm", x, w).unwrap();
    let shifted = g.add("shifted", mm, tiny).unwrap();
    let delta = g.sub("delta", shifted, mm).unwrap();
    let gelu = g.gelu_with_approximation("gelu", mm, "none").unwrap();
    let ln = g.layer_norm("ln", gelu, vec![3], 1e-9, None, None).unwrap();
    let sm = g.softmax("sm", ln).unwrap();
    let out = g.add("out", sm, delta).unwrap();
    g.set_output(out).unwrap();

    let inputs = vec![TensorValue::F64(vec![0.5, -1.25, 2.0, 1e-3, 3.5, -0.75])];
    let expected = ReferenceExecutor::new(g.clone())
        .unwrap()
        .execute_typed_positional(&inputs)
        .unwrap()
        .to_f64();
    let dir = scratch(&g.name);
    let code = pytorch::emit(&g).unwrap();
    assert!(code.contains("torch.float64"), "{code}");
    let spec = prepare_run(&dir, &code, &g, &inputs);
    let text = fs::read_to_string(&spec).unwrap();
    fs::write(
        &spec,
        text.replacen('{', "{\"output_dtype\": \"float64\", ", 1),
    )
    .unwrap();
    let runner = dir.join("runner.py");
    fs::write(&runner, RUNNER).unwrap();
    let run = Command::new(&python)
        .arg(&runner)
        .arg(&spec)
        .env("KMP_DUPLICATE_LIB_OK", "TRUE")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "{}",
        String::from_utf8_lossy(&run.stderr)
    );
    let actual = fs::read(dir.join("output.bin"))
        .unwrap()
        .as_chunks::<8>()
        .0
        .iter()
        .map(|chunk| f64::from_le_bytes(*chunk))
        .collect::<Vec<_>>();
    assert_eq!(actual.len(), expected.len());
    for (index, (a, e)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (a - e).abs() <= 1e-13 * (1.0 + e.abs()),
            "output {index} is {a}, reference {e}"
        );
    }
}
