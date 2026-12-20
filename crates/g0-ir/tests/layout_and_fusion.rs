use g0_ir::backends::rust;
use g0_ir::serialization::json;
use g0_ir::{
    optimize, optimize_with_options, DType, Graph, Operation, OptimizationOptions,
    ReferenceExecutor, TensorType, TensorValue, ValueId,
};

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn run(graph: &Graph, input: &[f32]) -> Vec<f32> {
    ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_positional(&[input])
        .unwrap()
}

fn sample(len: usize) -> Vec<f32> {
    (0..len)
        .map(|index| (index as f32 * 0.37).sin() * 3.0)
        .collect()
}

/// Elements copied by `Transpose` and `Slice` nodes.
fn copied_elements(graph: &Graph) -> usize {
    graph
        .nodes
        .iter()
        .filter(|node| matches!(node.operation, Operation::Transpose | Operation::Slice))
        .map(|node| {
            graph.values[node.outputs[0].0]
                .tensor
                .shape
                .iter()
                .product::<usize>()
        })
        .sum()
}

/// The `view`/`permute`/`select` chain `nn.MultiheadAttention` exports: one
/// packed projection `[batch, seq, 3 * heads * dim]` split into Q, K, V.
fn packed_projection_split() -> (Graph, Vec<usize>) {
    let shape = vec![2, 5, 24];
    let mut graph = Graph::new("packed_split");
    let input = graph.input("input", f32_tensor(&shape)).unwrap();
    let transposed = graph
        .transpose("to_seq_major", input, vec![1, 0, 2])
        .unwrap();
    let split = graph
        .reshape("split", transposed, vec![5, 2, 3, 8])
        .unwrap();
    let unsqueezed = graph.unsqueeze("unsqueezed", split, vec![0]).unwrap();
    let moved = graph
        .transpose("moved", unsqueezed, vec![3, 1, 2, 0, 4])
        .unwrap();
    let squeezed = graph.squeeze("squeezed", moved, vec![3]).unwrap();
    let mut heads = Vec::new();
    for index in 0..3 {
        let part = graph
            .slice(
                format!("part{index}"),
                squeezed,
                vec![index],
                vec![index + 1],
                Some(vec![0]),
                None,
            )
            .unwrap();
        let part = graph
            .squeeze(format!("part{index}_squeezed"), part, vec![0])
            .unwrap();
        let part = graph
            .reshape(format!("part{index}_heads"), part, vec![5, 4, 4])
            .unwrap();
        heads.push(
            graph
                .transpose(format!("part{index}_bh"), part, vec![1, 0, 2])
                .unwrap(),
        );
    }
    let scaled = graph.add("scaled", heads[0], heads[1]).unwrap();
    let output = graph.mul("output", scaled, heads[2]).unwrap();
    graph.set_output(output).unwrap();
    (graph, shape)
}

// verifies: REQ-OPT-007
#[test]
fn view_chains_collapse_to_one_copy_per_consumer() {
    let (graph, shape) = packed_projection_split();
    let input = sample(shape.iter().product());

    let result = optimize_with_options(&graph, OptimizationOptions::all()).unwrap();
    result.graph.validate().unwrap();

    assert_eq!(run(&result.graph, &input), run(&graph, &input));
    assert!(result.report.layout_rewrites > 0);
    let before = copied_elements(&graph);
    let after = copied_elements(&result.graph);
    assert!(
        after * 2 <= before,
        "copies before: {before}, after: {after}"
    );
    // Each consumer reads the source through one Slice and one Transpose.
    let count = |operation: Operation| {
        result
            .graph
            .nodes
            .iter()
            .filter(|node| node.operation == operation)
            .count()
    };
    assert_eq!(count(Operation::Transpose), 3);
    assert_eq!(count(Operation::Slice), 3);
}

// verifies: REQ-OPT-007
#[test]
fn layout_propagation_can_be_disabled_and_reaches_a_fixed_point() {
    let (graph, _) = packed_projection_split();

    let without = OptimizationOptions {
        layout_propagation: false,
        ..OptimizationOptions::all()
    };
    let plain = optimize_with_options(&graph, without).unwrap();
    assert_eq!(plain.report.layout_rewrites, 0);
    assert_eq!(copied_elements(&plain.graph), copied_elements(&graph));

    let once = optimize(&graph).unwrap();
    let twice = optimize_with_options(&once, OptimizationOptions::all()).unwrap();
    assert_eq!(twice.report.layout_rewrites, 0);
    assert_eq!(twice.graph, once);
}

// verifies: REQ-OPT-007
#[test]
fn reshapes_that_do_not_factor_into_axes_stay_correct() {
    // [3, 2] -> [6] -> [2, 3] regroups elements, so no pair of axes survives.
    let mut graph = Graph::new("regroup");
    let input = graph.input("input", f32_tensor(&[2, 3])).unwrap();
    let transposed = graph.transpose("transposed", input, vec![1, 0]).unwrap();
    let flat = graph.reshape("flat", transposed, vec![6]).unwrap();
    let regrouped = graph.reshape("regrouped", flat, vec![2, 3]).unwrap();
    let output = graph.transpose("output", regrouped, vec![1, 0]).unwrap();
    graph.set_output(output).unwrap();

    let optimized = optimize(&graph).unwrap();
    optimized.validate().unwrap();
    let input = sample(6);
    assert_eq!(run(&optimized, &input), run(&graph, &input));
}

// clarifies: REQ-OPT-007
#[test]
fn slices_of_unrelated_axes_and_unit_dimensions_stay_correct() {
    let mut graph = Graph::new("slice_units");
    let input = graph.input("input", f32_tensor(&[1, 6, 4])).unwrap();
    let leading = graph.squeeze("leading", input, vec![0]).unwrap();
    let rows = graph
        .slice("rows", leading, vec![1], vec![5], Some(vec![0]), None)
        .unwrap();
    let split = graph.reshape("split", rows, vec![4, 2, 2]).unwrap();
    let moved = graph.transpose("moved", split, vec![2, 0, 1]).unwrap();
    let output = graph.unsqueeze("output", moved, vec![1]).unwrap();
    graph.set_output(output).unwrap();

    let optimized = optimize(&graph).unwrap();
    optimized.validate().unwrap();
    let input = sample(24);
    assert_eq!(run(&optimized, &input), run(&graph, &input));
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len());
    for (actual, expected) in actual.iter().zip(expected) {
        assert!((actual - expected).abs() <= 1e-5, "{actual} != {expected}");
    }
}

/// A sequence-major projection and its way back, around attention-like views:
/// the transposes before the first and after the last `MatMul` belong to
/// neighboring layout chains and should merge with them.
fn projection_between_layouts() -> Graph {
    let mut graph = Graph::new("projection");
    let input = graph.input("input", f32_tensor(&[2, 4, 6])).unwrap();
    let weights = graph
        .constant_f32("weights", f32_tensor(&[6, 12]), sample(72))
        .unwrap();
    let bias = graph
        .constant_f32("bias", f32_tensor(&[12]), sample(12))
        .unwrap();
    let seq_major = graph.transpose("seq_major", input, vec![1, 0, 2]).unwrap();
    let projected = graph.matmul("projected", seq_major, weights).unwrap();
    let biased = graph.add("biased", projected, bias).unwrap();
    // Heads split off the projection, attention-style.
    let heads = graph.reshape("heads", biased, vec![4, 2, 3, 4]).unwrap();
    let by_head = graph.transpose("by_head", heads, vec![2, 1, 0, 3]).unwrap();
    let back = graph.transpose("back", by_head, vec![2, 1, 0, 3]).unwrap();
    let merged = graph.reshape("merged", back, vec![8, 12]).unwrap();
    let out_weights = graph
        .constant_f32("out_weights", f32_tensor(&[12, 6]), sample(72))
        .unwrap();
    let out = graph.matmul("out", merged, out_weights).unwrap();
    let rows = graph.reshape("rows", out, vec![4, 2, 6]).unwrap();
    let batch_major = graph.transpose("batch_major", rows, vec![1, 0, 2]).unwrap();
    let output = graph.add("output", input, batch_major).unwrap();
    graph.set_output(output).unwrap();
    graph
}

// verifies: REQ-OPT-007
#[test]
fn layout_chains_move_across_row_wise_operations() {
    let graph = projection_between_layouts();
    let input = sample(48);

    let result = optimize(&graph).unwrap();
    result.validate().unwrap();

    assert_close(&run(&result, &input), &run(&graph, &input));
    let transposes = |graph: &Graph| count(graph, Operation::Transpose);
    assert_eq!(transposes(&graph), 4);
    // The head split and its inverse cancel, and the sequence-major
    // transposes leave no copy behind.
    assert_eq!(transposes(&result), 0, "{}", json::to_json(&result));
}

/// `Where(Not(any(x != c)), 0, Softmax(x))`, the padding mask PyTorch exports.
fn masked_attention_scores(mask_value: f32) -> Graph {
    let mut graph = Graph::new("masked_softmax");
    let scores = graph.input("scores", f32_tensor(&[2, 3, 4])).unwrap();
    let mask = graph
        .constant_f32("mask", f32_tensor(&[1]), vec![mask_value])
        .unwrap();
    let zeros = graph
        .constant_f32("zeros", f32_tensor(&[2, 3, 4]), vec![0.0; 24])
        .unwrap();
    let softmax = graph.softmax_with_axis("softmax", scores, -1).unwrap();
    let equal = graph
        .compare("equal", Operation::Equal, scores, mask)
        .unwrap();
    let differs = graph.logical_not("differs", equal).unwrap();
    let as_float = graph.cast("as_float", differs, DType::Float32).unwrap();
    let any = graph.reduce_max("any", as_float, vec![-1], true).unwrap();
    let any = graph.cast("any_bool", any, DType::Bool).unwrap();
    let all_masked = graph.logical_not("all_masked", any).unwrap();
    let output = graph
        .where_select("output", all_masked, zeros, softmax)
        .unwrap();
    graph.set_output(output).unwrap();
    graph
}

fn count(graph: &Graph, operation: Operation) -> usize {
    graph
        .nodes
        .iter()
        .filter(|node| node.operation == operation)
        .count()
}

fn scores_with_masked_rows(mask_value: f32) -> Vec<f32> {
    let mut scores = sample(24);
    // Row 1 is fully masked; row 4 masks its last two entries only.
    scores[4..8].fill(mask_value);
    scores[18..20].fill(mask_value);
    scores
}

// verifies: REQ-OPT-008
#[test]
fn masked_softmax_fusion_is_opt_in_and_keeps_results() {
    let mask_value = -3.4028235e38_f32;
    let graph = masked_attention_scores(mask_value);
    let input = scores_with_masked_rows(mask_value);

    let default = optimize(&graph).unwrap();
    assert_eq!(count(&default, Operation::MaskedSoftmax), 0);
    assert_eq!(count(&default, Operation::Softmax), 1);

    let fused = optimize_with_options(&graph, OptimizationOptions::all().with_fusions()).unwrap();
    fused.graph.validate().unwrap();
    assert_eq!(fused.report.masked_softmaxes_fused, 1);
    assert_eq!(count(&fused.graph, Operation::MaskedSoftmax), 1);
    for gone in [
        Operation::Softmax,
        Operation::Equal,
        Operation::Not,
        Operation::Cast,
        Operation::ReduceMax,
        Operation::Where,
    ] {
        assert_eq!(count(&fused.graph, gone.clone()), 0, "{gone} remained");
    }
    assert_eq!(fused.graph.opset_version, 4);

    let expected = run(&graph, &input);
    let actual = run(&fused.graph, &input);
    assert_eq!(actual, expected);
    // The fully masked row is exactly zero, a partly masked row sums to one.
    assert!(actual[4..8].iter().all(|value| *value == 0.0));
    assert!((actual[16..20].iter().sum::<f32>() - 1.0).abs() < 1e-6);
}

// verifies: REQ-OPT-008
#[test]
fn masked_softmax_requires_the_exact_pattern() {
    let mask_value = -3.4028235e38_f32;
    let mut graph = Graph::new("not_a_mask");
    let scores = graph.input("scores", f32_tensor(&[2, 4])).unwrap();
    let mask = graph
        .constant_f32("mask", f32_tensor(&[1]), vec![mask_value])
        .unwrap();
    let ones = graph
        .constant_f32("ones", f32_tensor(&[2, 4]), vec![1.0; 8])
        .unwrap();
    let softmax = graph.softmax_with_axis("softmax", scores, -1).unwrap();
    let equal = graph
        .compare("equal", Operation::Equal, scores, mask)
        .unwrap();
    let differs = graph.logical_not("differs", equal).unwrap();
    let as_float = graph.cast("as_float", differs, DType::Float32).unwrap();
    let any = graph.reduce_max("any", as_float, vec![-1], true).unwrap();
    let any = graph.cast("any_bool", any, DType::Bool).unwrap();
    let all_masked = graph.logical_not("all_masked", any).unwrap();
    // Replaces masked rows with ones, not zeros.
    let output = graph
        .where_select("output", all_masked, ones, softmax)
        .unwrap();
    graph.set_output(output).unwrap();

    let fused = optimize_with_options(&graph, OptimizationOptions::all().with_fusions()).unwrap();
    assert_eq!(fused.report.masked_softmaxes_fused, 0);
    assert_eq!(count(&fused.graph, Operation::MaskedSoftmax), 0);
}

// verifies: REQ-RUST-011
#[test]
fn rust_backend_emits_masked_softmax_and_other_backends_keep_the_pattern() {
    let mask_value = -3.4028235e38_f32;
    let graph = masked_attention_scores(mask_value);

    let code = rust::emit(&graph).unwrap();
    assert!(code.contains("g0_ir_masked_softmax_last_axis_in_place(&mut"));
    let unfused = rust::emit_unoptimized(&graph).unwrap();
    assert!(!unfused.contains("g0_ir_masked_softmax_last_axis_in_place(&mut"));

    // Generic optimize() does not fuse into MaskedSoftmax so backends that do not
    // support MaskedSoftmax keep the unfused Softmax + Where pattern.
    let generic = optimize(&graph).unwrap();
    assert_eq!(count(&generic, Operation::MaskedSoftmax), 0);
}

// clarifies: REQ-OPS-048
#[test]
fn masked_softmax_round_trips_through_json_and_validates_its_mask() {
    let mut graph = Graph::new("fused");
    let scores = graph.input("scores", f32_tensor(&[2, 4])).unwrap();
    let output = graph.masked_softmax("output", scores, -1, -1.0e9).unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(graph.opset_version, 4);
    graph.validate().unwrap();

    let text = json::to_json(&graph);
    let parsed = json::from_json(&text).unwrap();
    assert_eq!(parsed, graph);

    let value: ValueId = graph.outputs[0];
    let node = graph.values[value.0].producer.unwrap();
    let mut broken = graph.clone();
    broken.nodes[node.0].attributes.remove("mask_value");
    assert!(broken.validate().is_err());

    let result = ReferenceExecutor::new(graph)
        .unwrap()
        .execute_typed_positional(&[TensorValue::F32(vec![-1.0e9; 8])])
        .unwrap();
    assert_eq!(result, TensorValue::F32(vec![0.0; 8]));
}
