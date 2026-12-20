//! Runs generated Core AI programs through the real runtime and compares the
//! results with the reference executor.
//!
//! The tests need the pinned Core AI environment in `plugins/coreai/.venv`
//! (macOS 27). Bazel can opt in via G0_IR_BACKEND_ROOT.

use std::fs;
use std::path::PathBuf;
use std::process::Command;

use g0_ir::{DType, Graph, ReferenceExecutor, TensorType, TensorValue, ValueId};
use g0_ir_coreai as coreai;

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn constant(graph: &mut Graph, name: &str, shape: &[usize], scale: f32) -> ValueId {
    let count = shape.iter().product::<usize>();
    let data: Vec<f32> = (0..count)
        .map(|index| ((index * 7 + 3) % 11) as f32 * 0.25 * scale - 0.5)
        .collect();
    graph.constant_f32(name, f32_tensor(shape), data).unwrap()
}

fn manifest_dir() -> Option<PathBuf> {
    if std::env::var_os("TEST_SRCDIR").is_some() {
        return std::env::var_os("G0_IR_BACKEND_ROOT").map(PathBuf::from);
    }
    std::env::var_os("CARGO_MANIFEST_DIR").map(|dir| PathBuf::from(dir).join("../.."))
}

fn core_ai_python() -> Option<PathBuf> {
    let python = manifest_dir()?.join("plugins/coreai/.venv/bin/python");
    python.exists().then_some(python)
}

fn assert_core_ai_matches_executor(graph: Graph) {
    let inputs = graph
        .inputs
        .iter()
        .map(|id| {
            let count = graph.values[id.0].tensor.shape.iter().product::<usize>();
            TensorValue::F32(
                (0..count)
                    .map(|index| ((index * 5 + 1) % 9) as f32 * 0.3 - 1.0)
                    .collect(),
            )
        })
        .collect::<Vec<_>>();
    assert_core_ai_matches_executor_with(graph, inputs);
}

fn assert_core_ai_matches_executor_with(graph: Graph, inputs: Vec<TensorValue>) {
    let Some(python) = core_ai_python() else {
        eprintln!("skipping: plugins/coreai/.venv is not available");
        return;
    };
    let expected = ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_typed_positional(&inputs)
        .unwrap()
        .to_f32();

    let (_, actual) = execute_core_ai(&python, &graph, &inputs);
    assert_eq!(actual.len(), expected.len(), "{}", graph.name);
    for (index, (actual, expected)) in actual.iter().zip(&expected).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-4 + 1e-4 * expected.abs(),
            "{}: index {index}: {actual} vs {expected}",
            graph.name
        );
    }
}

// verifies: REQ-COREAI-004
#[test]
fn accepted_corpus_runs_in_core_ai() {
    use g0_ir::conformance::{accepted, Corpus};
    let Some(python) = core_ai_python() else {
        assert!(
            std::env::var_os("G0_IR_REQUIRE_BACKENDS").is_none(),
            "Core AI environment required"
        );
        eprintln!("skipping: Core AI environment unavailable");
        return;
    };
    let corpus = Corpus::load(
        manifest_dir()
            .unwrap()
            .join("crates/g0-ir/tests/fixtures/conformance"),
    )
    .unwrap();
    let reports = corpus.check_backend(&coreai::CoreAiBackend).unwrap();
    for name in accepted(&reports) {
        let case = corpus.case(name).unwrap();
        let inputs = case
            .inputs
            .iter()
            .map(|(_, data)| data.clone())
            .collect::<Vec<_>>();
        let (shape, actual) = execute_core_ai(&python, &case.graph, &inputs);
        case.compare_typed("coreai", &[(shape, TensorValue::F32(actual))], 1e-4)
            .unwrap();
    }
}

fn execute_core_ai(
    python: &std::path::Path,
    graph: &Graph,
    inputs: &[TensorValue],
) -> (Vec<usize>, Vec<f32>) {
    let root = manifest_dir().unwrap();
    let directory = std::env::temp_dir().join(format!(
        "g0_ir_coreai_e2e_{}_{}",
        graph.name,
        std::process::id()
    ));
    fs::create_dir_all(&directory).unwrap();
    let script = directory.join("program.py");
    let model = directory.join("model.aimodel");
    fs::write(&script, coreai::emit(graph).unwrap()).unwrap();

    let build = Command::new(python)
        .arg(&script)
        .arg(&model)
        .output()
        .unwrap();
    assert!(
        build.status.success(),
        "Core AI authoring failed:\n{}",
        String::from_utf8_lossy(&build.stderr)
    );

    let request = graph
        .inputs
        .iter()
        .zip(inputs)
        .map(|(id, data)| {
            let value = &graph.values[id.0];
            let (dtype, values) = match data {
                TensorValue::F32(values) => ("float32", format!("{values:?}")),
                TensorValue::I64(values) => (
                    if value.tensor.dtype == DType::Int32 {
                        "int32"
                    } else {
                        "int64"
                    },
                    format!("{values:?}"),
                ),
                TensorValue::Bool(values) => ("bool", format!("{values:?}")),
                other => panic!("Core AI has no input of this type: {other:?}"),
            };
            format!(
                "\"{}\": {{\"shape\": {:?}, \"dtype\": \"{dtype}\", \"data\": {values}}}",
                value.name.as_deref().unwrap(),
                value.tensor.shape,
            )
        })
        .collect::<Vec<_>>()
        .join(", ");
    let request_path = directory.join("inputs.json");
    fs::write(&request_path, format!("{{{request}}}")).unwrap();
    let run = Command::new(python)
        .arg(root.join("plugins/coreai/run_graph.py"))
        .arg(&model)
        .arg(&graph.name)
        .arg(&request_path)
        .arg("--shape")
        .output()
        .unwrap();
    assert!(
        run.status.success(),
        "Core AI execution failed for {}:\n{}",
        graph.name,
        String::from_utf8_lossy(&run.stderr)
    );
    let stdout = String::from_utf8(run.stdout).unwrap();
    let (shape, values) = stdout.split_once('\n').unwrap();
    let shape = shape
        .split_whitespace()
        .map(|n| n.parse().unwrap())
        .collect();
    let actual = values
        .trim()
        .trim_start_matches('[')
        .trim_end_matches(']')
        .split(',')
        .filter(|part| !part.trim().is_empty())
        .map(|part| part.trim().parse::<f32>().unwrap())
        .collect::<Vec<_>>();
    let _ = fs::remove_dir_all(&directory);
    (shape, actual)
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_elementwise_and_reduction_operations() {
    let mut graph = Graph::new("elementwise_reduction");
    let input = graph.input("input", f32_tensor(&[2, 3])).unwrap();
    let offset = constant(&mut graph, "offset", &[3], 1.0);
    let shifted = graph.sub("shifted", input, offset).unwrap();
    let scale = constant(&mut graph, "scale", &[2, 1], 1.0);
    let scaled = graph.mul("scaled", shifted, scale).unwrap();
    let divisor = graph
        .constant_f32("divisor", f32_tensor(&[1]), vec![2.0])
        .unwrap();
    let divided = graph.div("divided", scaled, divisor).unwrap();
    let negated = graph.neg("negated", divided).unwrap();
    let activated = graph.gelu("activated", negated).unwrap();
    let swish = graph.silu("swish", activated).unwrap();
    let exponent = graph.exp("exponent", swish).unwrap();
    let root = graph.sqrt("root", exponent).unwrap();
    let mean = graph.reduce_mean("mean", root, vec![-1], false).unwrap();
    let total = graph.reduce_sum("total", root, vec![0, 1], true).unwrap();
    let maximum = graph.reduce_max("maximum", root, vec![0], true).unwrap();
    let flat_max = graph.reshape("flat_max", maximum, vec![3]).unwrap();
    let joined = graph.add("joined", flat_max, total).unwrap();
    let joined = graph.reshape("joined_flat", joined, vec![3]).unwrap();
    let output = graph.concat("output", vec![mean, joined], 0).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_batched_matmul_and_softmax_on_any_axis() {
    let mut graph = Graph::new("matmul_softmax");
    let left = graph.input("left", f32_tensor(&[2, 2, 3])).unwrap();
    let right = constant(&mut graph, "right", &[3, 2], 1.0);
    let product = graph.matmul("product", left, right).unwrap();
    let softmaxed = graph.softmax_with_axis("softmaxed", product, 0).unwrap();
    let output = graph.softmax_with_axis("output", softmaxed, 1).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_shape_operations() {
    let mut graph = Graph::new("shape_operations");
    let input = graph.input("input", f32_tensor(&[1, 4, 2])).unwrap();
    let sliced = graph
        .slice(
            "sliced",
            input,
            vec![-1, 0],
            vec![0, 2],
            Some(vec![1, 2]),
            Some(vec![-2, 1]),
        )
        .unwrap();
    let squeezed = graph.squeeze("squeezed", sliced, vec![0]).unwrap();
    let unsqueezed = graph.unsqueeze("unsqueezed", squeezed, vec![0, 3]).unwrap();
    let expanded = graph
        .expand("expanded", unsqueezed, vec![2, 2, 2, 1])
        .unwrap();
    let padded = graph
        .pad("padded", expanded, vec![0, 1, 0, 0, 0, 0, 1, 2], 0.5)
        .unwrap();
    let transposed = graph
        .transpose("transposed", padded, vec![3, 0, 2, 1])
        .unwrap();
    let output = graph.reshape("output", transposed, vec![54]).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_cnn_operations() {
    let mut graph = Graph::new("cnn");
    let input = graph.input("input", f32_tensor(&[1, 2, 5, 5])).unwrap();
    let weights = constant(&mut graph, "weights", &[4, 1, 3, 3], 0.5);
    let bias = constant(&mut graph, "bias", &[4], 1.0);
    let convolved = graph
        .conv2d(
            "convolved",
            input,
            weights,
            Some(bias),
            [1, 1],
            [1, 1, 1, 1],
            [1, 1],
            2,
        )
        .unwrap();
    let scale = constant(&mut graph, "scale", &[4], 1.0);
    let shift = constant(&mut graph, "shift", &[4], 0.5);
    let mean = constant(&mut graph, "mean", &[4], 0.25);
    let variance = graph
        .constant_f32("variance", f32_tensor(&[4]), vec![1.0, 2.0, 0.5, 3.0])
        .unwrap();
    let normalized = graph
        .batch_norm2d("normalized", convolved, scale, shift, mean, variance, 1e-5)
        .unwrap();
    let relu = graph.relu("relu", normalized).unwrap();
    let pooled = graph
        .max_pool2d("pooled", relu, [2, 2], [2, 2], [0, 0, 0, 0])
        .unwrap();
    let averaged = graph
        .average_pool2d("averaged", pooled, [2, 2], [1, 1], [1, 1, 0, 0])
        .unwrap();
    let output = graph.reshape("output", averaged, vec![4 * 2 * 2]).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_padded_max_pooling() {
    let mut graph = Graph::new("padded_max_pool");
    let input = graph.input("input", f32_tensor(&[1, 1, 3, 3])).unwrap();
    let output = graph
        .max_pool2d("output", input, [2, 2], [2, 2], [1, 1, 1, 1])
        .unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_normalization_operations() {
    let mut graph = Graph::new("normalizations");
    let input = graph.input("input", f32_tensor(&[2, 3, 4])).unwrap();
    let scale = constant(&mut graph, "scale", &[4], 1.0);
    let bias = constant(&mut graph, "bias", &[4], 0.5);
    let layered = graph
        .layer_norm("layered", input, vec![4], 1e-5, Some(scale), Some(bias))
        .unwrap();
    let rms_scale = constant(&mut graph, "rms_scale", &[3, 4], 0.75);
    let output = graph
        .rms_norm("output", layered, vec![3, 4], 1e-5, Some(rms_scale))
        .unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// verifies: REQ-COREAI-004
#[test]
fn core_ai_runs_gather_with_integer_indices_on_any_axis() {
    let mut graph = Graph::new("embedding");
    let ids = graph
        .input("ids", TensorType::new(DType::Int32, vec![2, 2]))
        .unwrap();
    let table = constant(&mut graph, "table", &[5, 3], 1.0);
    let embedded = graph.gather("embedded", table, ids, 0).unwrap();
    let picks = graph
        .constant_i64("picks", TensorType::new(DType::Int32, vec![2]), vec![2, -3])
        .unwrap();
    let columns = graph.gather("columns", embedded, picks, 2).unwrap();
    let rows = graph
        .constant_i64("rows", TensorType::new(DType::Int32, vec![1]), vec![-1])
        .unwrap();
    let output = graph.gather("output", columns, rows, 1).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor_with(graph, vec![TensorValue::I64(vec![4, 0, -1, 2])]);
}

// verifies: REQ-COREAI-004
#[test]
fn core_ai_runs_where_with_boolean_masks() {
    let mut graph = Graph::new("masked");
    let mask = graph
        .input("mask", TensorType::new(DType::Bool, vec![2, 1]))
        .unwrap();
    let scores = graph.input("scores", f32_tensor(&[2, 2])).unwrap();
    let floor = graph
        .constant_f32("floor", f32_tensor(&[1]), vec![-1e9])
        .unwrap();
    let masked = graph.where_select("masked", mask, scores, floor).unwrap();
    let causal = graph
        .constant_bool(
            "causal",
            TensorType::new(DType::Bool, vec![2, 2]),
            vec![true, false, true, true],
        )
        .unwrap();
    let zero = graph
        .constant_f32("zero", f32_tensor(&[1]), vec![0.0])
        .unwrap();
    let output = graph.where_select("output", causal, masked, zero).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor_with(
        graph,
        vec![
            TensorValue::Bool(vec![true, false]),
            TensorValue::F32(vec![1.0, 2.0, 3.0, 4.0]),
        ],
    );
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_comparisons_logical_operations_and_casts() {
    let mut graph = Graph::new("compare_cast");
    let scores = graph.input("scores", f32_tensor(&[2, 3])).unwrap();
    let padding = graph
        .input("padding", TensorType::new(DType::Int64, vec![2, 1]))
        .unwrap();
    let zero = graph
        .constant_i64("zero", TensorType::new(DType::Int64, vec![1]), vec![0])
        .unwrap();
    let keep_row = graph
        .compare("keep_row", g0_ir::Operation::Equal, padding, zero)
        .unwrap();
    let threshold = graph
        .constant_f32("threshold", f32_tensor(&[3]), vec![0.0, 0.5, -0.5])
        .unwrap();
    let high = graph
        .compare("high", g0_ir::Operation::GreaterOrEqual, scores, threshold)
        .unwrap();
    let low = graph
        .compare("low", g0_ir::Operation::LessOrEqual, scores, threshold)
        .unwrap();
    let less = graph
        .compare("less", g0_ir::Operation::Less, scores, threshold)
        .unwrap();
    let either = graph.logical_or("either", high, less).unwrap();
    let both = graph.logical_and("both", either, keep_row).unwrap();
    let hidden = graph.logical_not("hidden", low).unwrap();
    let as_float = graph.cast("as_float", both, DType::Float32).unwrap();
    let hidden_float = graph.cast("hidden_float", hidden, DType::Float32).unwrap();
    let output = graph.add("output", as_float, hidden_float).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor_with(
        graph,
        vec![
            TensorValue::F32(vec![-1.0, 0.5, 0.0, 0.25, 2.0, -0.5]),
            TensorValue::I64(vec![0, 1]),
        ],
    );
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_a_causal_mask_built_from_range() {
    let mut graph = Graph::new("causal_mask");
    let rows = graph.range("rows", 0.0, 3.0, 1.0, DType::Int64).unwrap();
    let rows = graph.unsqueeze("rows_column", rows, vec![1]).unwrap();
    let columns = graph.range("columns", 0.0, 3.0, 1.0, DType::Int64).unwrap();
    let visible = graph
        .compare("visible", g0_ir::Operation::LessOrEqual, columns, rows)
        .unwrap();
    let scores = graph.input("scores", f32_tensor(&[3, 3])).unwrap();
    let floor = graph
        .constant_f32("floor", f32_tensor(&[1]), vec![-1e9])
        .unwrap();
    let masked = graph
        .where_select("masked", visible, scores, floor)
        .unwrap();
    let output = graph.softmax("output", masked).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_runs_erf_log_and_exact_gelu() {
    let mut graph = Graph::new("special");
    let input = graph.input("input", f32_tensor(&[2, 3])).unwrap();
    let erf = graph.erf("erf", input).unwrap();
    let exact = graph
        .gelu_with_approximation("exact", input, "none")
        .unwrap();
    let positive = graph.exp("positive", erf).unwrap();
    let log = graph.log("log", positive).unwrap();
    let output = graph.add("output", log, exact).unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor(graph);
}

// clarifies: REQ-COREAI-004
#[test]
fn core_ai_reshapes_boolean_masks() {
    let mut graph = Graph::new("mask_reshape");
    let padding = graph
        .input("padding", TensorType::new(DType::Int64, vec![2, 3]))
        .unwrap();
    let zero = graph
        .constant_i64("zero", TensorType::new(DType::Int64, vec![1]), vec![0])
        .unwrap();
    let keep = graph
        .compare("keep", g0_ir::Operation::Equal, padding, zero)
        .unwrap();
    let column = graph.unsqueeze("column", keep, vec![1]).unwrap();
    let expanded = graph.expand("expanded", column, vec![2, 2, 3]).unwrap();
    let swapped = graph.transpose("swapped", expanded, vec![1, 0, 2]).unwrap();
    let scores = graph.input("scores", f32_tensor(&[2, 2, 3])).unwrap();
    let floor = graph
        .constant_f32("floor", f32_tensor(&[1]), vec![-1e9])
        .unwrap();
    let output = graph
        .where_select("output", swapped, scores, floor)
        .unwrap();
    graph.set_output(output).unwrap();
    assert_core_ai_matches_executor_with(
        graph,
        vec![
            TensorValue::I64(vec![0, 0, 1, 0, 1, 1]),
            TensorValue::F32((0..12).map(|value| value as f32).collect()),
        ],
    );
}
