use g0_ir::{
    optimize, optimize_with_options, DType, Graph, Operation, OptimizationOptions, TensorData,
    TensorType,
};

// verifies: REQ-OPT-002
// verifies: REQ-OPT-004
#[test]
fn removes_dead_nodes_and_identity_shape_operations() {
    let mut graph = Graph::new("identities");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let reshaped = graph.reshape("reshaped", input, vec![2, 3]).unwrap();
    let transposed = graph.transpose("transposed", reshaped, vec![0, 1]).unwrap();
    let dead = graph.relu("dead", input).unwrap();
    graph.set_output(transposed).unwrap();

    let result = optimize_with_options(&graph, OptimizationOptions::all()).unwrap();

    assert_eq!(result.graph.inputs.len(), 1);
    assert_eq!(result.graph.outputs, result.graph.inputs);
    assert_eq!(result.graph.nodes.len(), 1);
    assert_eq!(result.report.identities_eliminated, 2);
    assert_eq!(result.report.removed_nodes, 3);
    assert!(!result
        .graph
        .nodes
        .iter()
        .any(|node| node.operation == Operation::ReLU));
    assert!(graph.tensor(dead).is_ok());
    result.graph.validate().unwrap();
}

// verifies: REQ-OPT-004
#[test]
fn merges_transpose_chains_and_drops_cancelling_pairs() {
    let mut graph = Graph::new("transpose_chain");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3, 4]))
        .unwrap();
    let first = graph.transpose("first", input, vec![1, 0, 2]).unwrap();
    let second = graph.transpose("second", first, vec![2, 0, 1]).unwrap();
    let third = graph.transpose("third", second, vec![0, 2, 1]).unwrap();
    let back = graph.transpose("back", third, vec![0, 2, 1]).unwrap();
    let output = graph.relu("output", back).unwrap();
    graph.set_output(output).unwrap();

    let result = optimize_with_options(&graph, OptimizationOptions::all()).unwrap();
    result.graph.validate().unwrap();
    let transposes = result
        .graph
        .nodes
        .iter()
        .filter(|node| node.operation == Operation::Transpose)
        .count();
    assert_eq!(transposes, 1);
    assert_eq!(result.report.transposes_merged, 3);

    let data = (0..24).map(|index| index as f32).collect::<Vec<_>>();
    let run = |graph: &Graph| {
        g0_ir::ReferenceExecutor::new(graph.clone())
            .unwrap()
            .execute_positional(&[&data])
            .unwrap()
    };
    assert_eq!(run(&result.graph), run(&graph));
}

// verifies: REQ-OPT-006
#[test]
fn folds_constant_subgraphs_and_preserves_execution() {
    let mut graph = Graph::new("constant_folding");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let left = graph
        .constant_f32(
            "left",
            TensorType::new(DType::Float32, vec![2]),
            vec![1.0, 2.0],
        )
        .unwrap();
    let right = graph
        .constant_f32(
            "right",
            TensorType::new(DType::Float32, vec![2]),
            vec![3.0, 4.0],
        )
        .unwrap();
    let folded = graph.add("folded", left, right).unwrap();
    let output = graph.add("output", input, folded).unwrap();
    graph.set_output(output).unwrap();

    let before = g0_ir::ReferenceExecutor::new(graph.clone()).unwrap();
    let expected = before.execute(&[("input", &[10.0, 20.0])]).unwrap();
    let result = optimize(&graph).unwrap();
    let after = g0_ir::ReferenceExecutor::new(result.clone()).unwrap();
    let actual = after.execute(&[("input", &[10.0, 20.0])]).unwrap();

    assert_eq!(actual, expected);
    assert_eq!(result.nodes.len(), 3);
    assert_eq!(result.nodes[1].operation, Operation::Constant);
    assert_eq!(result.nodes[2].operation, Operation::Add);
    assert_eq!(
        result.values[result.nodes[1].outputs[0].0].data,
        Some(TensorData::Float32(vec![4.0, 6.0]))
    );
}

// verifies: REQ-OPT-006
#[test]
fn does_not_fold_external_or_non_finite_results() {
    let mut graph = Graph::new("conservative_folding");
    let left = graph
        .constant_f32("left", TensorType::new(DType::Float32, vec![1]), vec![1.0])
        .unwrap();
    let right = graph
        .constant_f32("right", TensorType::new(DType::Float32, vec![1]), vec![0.0])
        .unwrap();
    let output = graph.div("output", left, right).unwrap();
    graph.set_output(output).unwrap();

    let result = optimize(&graph).unwrap();

    assert_eq!(result.nodes.len(), graph.nodes.len());
    assert_eq!(result.nodes.last().unwrap().operation, Operation::Div);
    result.validate().unwrap();

    graph.values[right.0].data = Some(TensorData::External(g0_ir::ExternalTensorData {
        package: "unresolved.girw".into(),
        offset: 64,
        byte_length: 4,
        element_count: 1,
        storage_dtype: g0_ir::WeightStorageDType::Float32,
    }));
    let result = optimize_with_options(&graph, OptimizationOptions::all()).unwrap();
    assert_eq!(result.report.constants_folded, 0);
    assert_eq!(result.graph, graph);
}

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn sample_constant(graph: &mut Graph, name: &str, shape: &[usize]) -> g0_ir::ValueId {
    let count = shape.iter().product::<usize>();
    let data: Vec<f32> = (0..count)
        .map(|index| ((index * 5 + 2) % 9) as f32 * 0.25 + 0.25)
        .collect();
    graph.constant_f32(name, f32_tensor(shape), data).unwrap()
}

/// Builds an all-constant subgraph with `build`, adds a runtime input to it,
/// and checks that optimization preserves execution. `folds` states whether
/// the subgraph's final node must disappear into a constant.
fn assert_folding(
    name: &str,
    folds: bool,
    build: impl Fn(&mut Graph, g0_ir::ValueId) -> g0_ir::ValueId,
) {
    let mut graph = Graph::new(name);
    let source = sample_constant(&mut graph, "source", &[2, 3]);
    let folded = build(&mut graph, source);
    let shape = graph.tensor(folded).unwrap().shape.clone();
    let input = graph.input("input", f32_tensor(&shape)).unwrap();
    let output = graph.add("output", folded, input).unwrap();
    graph.set_output(output).unwrap();

    let runtime_input = (0..shape.iter().product::<usize>())
        .map(|index| index as f32 * 0.5 - 1.0)
        .collect::<Vec<_>>();
    let expected = g0_ir::ReferenceExecutor::new(graph.clone())
        .unwrap()
        .execute_positional(&[&runtime_input])
        .unwrap();

    let result = optimize_with_options(&graph, OptimizationOptions::all()).unwrap();
    result.graph.validate().unwrap();
    let actual = g0_ir::ReferenceExecutor::new(result.graph.clone())
        .unwrap()
        .execute_positional(&[&runtime_input])
        .unwrap();
    assert_eq!(actual, expected, "{name}: execution changed");
    if folds {
        assert!(
            result.report.constants_folded >= 1,
            "{name}: nothing folded"
        );
        assert!(
            result.graph.nodes.len() < graph.nodes.len(),
            "{name}: graph did not shrink"
        );
    } else {
        assert_eq!(
            result.report.constants_folded, 0,
            "{name}: unexpectedly folded"
        );
    }
}

// verifies: REQ-OPT-006
#[test]
fn folds_every_supported_operation_without_changing_results() {
    assert_folding("neg", true, |g, c| g.neg("n", c).unwrap());
    assert_folding("exp", true, |g, c| g.exp("n", c).unwrap());
    assert_folding("sqrt", true, |g, c| g.sqrt("n", c).unwrap());
    assert_folding("gelu", true, |g, c| g.gelu("n", c).unwrap());
    assert_folding("silu", true, |g, c| g.silu("n", c).unwrap());
    assert_folding("relu", true, |g, c| g.relu("n", c).unwrap());
    assert_folding("sigmoid", true, |g, c| g.sigmoid("n", c).unwrap());
    assert_folding("tanh", true, |g, c| g.tanh("n", c).unwrap());
    assert_folding("softmax", true, |g, c| g.softmax("n", c).unwrap());
    assert_folding("softmax_axis0", true, |g, c| {
        g.softmax_with_axis("n", c, 0).unwrap()
    });
    assert_folding("sub", true, |g, c| {
        let other = sample_constant(g, "other", &[3]);
        g.sub("n", c, other).unwrap()
    });
    assert_folding("mul", true, |g, c| {
        let other = sample_constant(g, "other", &[2, 1]);
        g.mul("n", c, other).unwrap()
    });
    assert_folding("div", true, |g, c| {
        let other = sample_constant(g, "other", &[3]);
        g.div("n", c, other).unwrap()
    });
    assert_folding("reduce_sum", true, |g, c| {
        g.reduce_sum("n", c, vec![1], false).unwrap()
    });
    assert_folding("reduce_mean", true, |g, c| {
        g.reduce_mean("n", c, vec![0], true).unwrap()
    });
    assert_folding("reduce_max", true, |g, c| {
        g.reduce_max("n", c, vec![-1], true).unwrap()
    });
    assert_folding("matmul", true, |g, c| {
        let other = sample_constant(g, "other", &[3, 2]);
        g.matmul("n", c, other).unwrap()
    });
    assert_folding("transpose", true, |g, c| {
        g.transpose("n", c, vec![1, 0]).unwrap()
    });
    assert_folding("reshape", true, |g, c| {
        g.reshape("n", c, vec![3, 2]).unwrap()
    });
    assert_folding("concat", true, |g, c| {
        let other = sample_constant(g, "other", &[2, 2]);
        g.concat("n", vec![c, other], 1).unwrap()
    });
    assert_folding("slice", true, |g, c| {
        g.slice("n", c, vec![1], vec![3], Some(vec![1]), Some(vec![1]))
            .unwrap()
    });
    assert_folding("squeeze", true, |g, c| {
        let unit = g.reshape("unit", c, vec![1, 2, 3]).unwrap();
        g.squeeze("n", unit, vec![0]).unwrap()
    });
    assert_folding("unsqueeze", true, |g, c| {
        g.unsqueeze("n", c, vec![0]).unwrap()
    });
    assert_folding("layer_norm", true, |g, c| {
        g.layer_norm("n", c, vec![3], 1e-5, None, None).unwrap()
    });
    assert_folding("rms_norm", true, |g, c| {
        g.rms_norm("n", c, vec![3], 1e-5, None).unwrap()
    });
    assert_folding("pool", true, |g, c| {
        let image = g.reshape("image", c, vec![1, 1, 2, 3]).unwrap();
        g.max_pool2d("n", image, [1, 2], [1, 1], [0, 0, 0, 0])
            .unwrap()
    });
    assert_folding("conv", true, |g, c| {
        let image = g.reshape("image", c, vec![1, 1, 2, 3]).unwrap();
        let kernel = sample_constant(g, "kernel", &[2, 1, 1, 2]);
        g.conv2d("n", image, kernel, None, [1, 1], [0, 0, 0, 0], [1, 1], 1)
            .unwrap()
    });
    assert_folding("batch_norm", true, |g, c| {
        let image = g.reshape("image", c, vec![1, 3, 1, 2]).unwrap();
        let scale = sample_constant(g, "scale", &[3]);
        let bias = sample_constant(g, "bias", &[3]);
        let mean = sample_constant(g, "mean", &[3]);
        let variance = sample_constant(g, "variance", &[3]);
        g.batch_norm2d("n", image, scale, bias, mean, variance, 1e-5)
            .unwrap()
    });
}

// verifies: REQ-OPT-006
#[test]
fn keeps_operations_that_only_enlarge_their_input() {
    assert_folding("expand", false, |g, c| {
        g.expand("n", c, vec![4, 2, 3]).unwrap()
    });
    assert_folding("pad", false, |g, c| {
        g.pad("n", c, vec![0, 1, 0, 1], 0.0).unwrap()
    });
}

// verifies: REQ-OPT-003
// verifies: REQ-OPT-006
#[test]
fn a_graph_of_constants_collapses_to_one_node() {
    let mut graph = Graph::new("all_constants");
    let left = sample_constant(&mut graph, "left", &[2, 2]);
    let right = sample_constant(&mut graph, "right", &[2, 2]);
    let sum = graph.add("sum", left, right).unwrap();
    let output = graph.relu("output", sum).unwrap();
    graph.set_output(output).unwrap();

    let result = optimize_with_options(&graph, OptimizationOptions::all()).unwrap();
    assert_eq!(result.graph.nodes.len(), 1);
    assert_eq!(result.graph.nodes[0].operation, Operation::Constant);
    assert_eq!(result.report.constants_folded, 2);
    assert_eq!(result.report.removed_nodes, 3);
}

// verifies: REQ-OPT-003
#[test]
fn disabled_passes_rebuild_the_graph_unchanged() {
    let mut graph = Graph::new("no_passes");
    let input = graph.input("input", f32_tensor(&[2, 3])).unwrap();
    let constant = sample_constant(&mut graph, "constant", &[2, 3]);
    let folded = graph.neg("folded", constant).unwrap();
    let identity = graph.reshape("identity", input, vec![2, 3]).unwrap();
    let dead = graph.relu("dead", input).unwrap();
    let output = graph.add("output", folded, identity).unwrap();
    graph.set_output(output).unwrap();
    let _ = dead;

    let result = optimize_with_options(&graph, OptimizationOptions::none()).unwrap();
    assert_eq!(result.report.nodes_before, graph.nodes.len());
    assert_eq!(result.report.nodes_after, graph.nodes.len());
    assert_eq!(result.graph.nodes.len(), graph.nodes.len());
    assert_eq!(result.report.removed_nodes, 0);
    assert_eq!(result.report.identities_eliminated, 0);
    assert_eq!(result.report.constants_folded, 0);
    // Rebuilding follows topological order, so compare the operations as sets.
    let names = |graph: &Graph| {
        let mut names = graph
            .nodes
            .iter()
            .map(|node| node.operation.as_str())
            .collect::<Vec<_>>();
        names.sort_unstable();
        names
    };
    assert_eq!(names(&graph), names(&result.graph));
}

// verifies: REQ-OPT-003
#[test]
fn each_pass_can_be_enabled_on_its_own() {
    let mut graph = Graph::new("single_passes");
    let input = graph.input("input", f32_tensor(&[2, 3])).unwrap();
    let constant = sample_constant(&mut graph, "constant", &[2, 3]);
    let folded = graph.neg("folded", constant).unwrap();
    let identity = graph.reshape("identity", input, vec![2, 3]).unwrap();
    let dead = graph.relu("dead", input).unwrap();
    let output = graph.add("output", folded, identity).unwrap();
    graph.set_output(output).unwrap();
    let _ = dead;

    let only = |dead_code_elimination, identity_elimination, constant_folding| {
        optimize_with_options(
            &graph,
            OptimizationOptions {
                dead_code_elimination,
                identity_elimination,
                constant_folding,
                ..OptimizationOptions::none()
            },
        )
        .unwrap()
        .report
    };
    assert_eq!(only(true, false, false).removed_nodes, 1);
    assert_eq!(only(false, true, false).identities_eliminated, 1);
    assert_eq!(only(false, false, true).constants_folded, 1);
}

// verifies: REQ-OPT-001
#[test]
fn optimization_does_not_mutate_its_input_and_is_idempotent() {
    let mut graph = Graph::new("idempotent");
    let input = graph.input("input", f32_tensor(&[2, 3])).unwrap();
    let constant = sample_constant(&mut graph, "constant", &[2, 3]);
    let folded = graph.exp("folded", constant).unwrap();
    let output = graph.mul("output", input, folded).unwrap();
    graph.set_output(output).unwrap();
    let snapshot = graph.clone();

    let once = optimize(&graph).unwrap();
    assert_eq!(graph, snapshot);
    let twice = optimize(&once).unwrap();
    assert_eq!(once, twice);

    graph.outputs[0] = g0_ir::ValueId(graph.values.len());
    let error = graph.validate().unwrap_err();
    assert_eq!(
        optimize(&graph),
        Err(g0_ir::OptimizeError::Validation(error))
    );
}

// verifies: REQ-OPT-005
#[test]
fn matmul_elides_only_redundant_batch_expansion() {
    for batch in [1, 2] {
        let mut graph = Graph::new("batch");
        let x = graph.input("x", f32_tensor(&[batch, 1, 2])).unwrap();
        let w = graph.input("w", f32_tensor(&[2, 1])).unwrap();
        let expanded = graph.expand("expanded", w, [2, 2, 1]).unwrap();
        let y = graph.matmul("y", x, expanded).unwrap();
        graph.set_output(y).unwrap();
        let result = optimize(&graph).unwrap();
        assert_eq!(
            result
                .nodes
                .iter()
                .any(|n| n.operation == Operation::Expand),
            batch == 1
        );
        let x = [1., 2., 3., 4.];
        let output = g0_ir::ReferenceExecutor::new(result)
            .unwrap()
            .execute_positional(&[&x[..batch * 2], &[1., 2.]])
            .unwrap();
        assert_eq!(output, [5., if batch == 1 { 5. } else { 11. }]);
    }
}

// verifies: REQ-OPT-002
// verifies: REQ-OPT-003
// verifies: REQ-OPT-004
// verifies: REQ-OPT-010
#[test]
fn rebuilding_preserves_ports_and_state_after_compaction() {
    let mut graph = Graph::new("ports");
    let h = graph.input("h", f32_tensor(&[2])).unwrap();
    graph.relu("dead", h).unwrap();
    let x = graph.input("x", f32_tensor(&[2])).unwrap();
    graph.input("unused", f32_tensor(&[2])).unwrap();
    let row = graph.reshape("row", x, [1, 2]).unwrap();
    let column = graph.reshape("column", row, [2, 1]).unwrap();
    let next = graph.add("next", h, x).unwrap();
    graph.outputs = vec![column, next, h];
    graph.add_state_with_depth(h, next, 2).unwrap();

    let result = optimize_with_options(&graph, OptimizationOptions::default()).unwrap();
    assert_eq!(result.report.reshapes_merged, 1);
    assert_eq!(result.report.nodes_before, 7);
    assert_eq!(result.report.nodes_after, 5);
    assert_eq!(result.report.removed_nodes, 2);
    assert_eq!(result.graph.state, graph.state);
    assert_eq!(result.graph, optimize(&result.graph).unwrap());
    let original = g0_ir::ReferenceExecutor::new(graph).unwrap();
    let optimized = g0_ir::ReferenceExecutor::new(result.graph).unwrap();
    let mut before = original.initial_state().unwrap();
    let mut after = optimized.initial_state().unwrap();
    for i in 1..=6 {
        let inputs = [vec![i as f32, -1.].into(), vec![5f32, 6.].into()];
        assert_eq!(
            original.execute_step(&mut before, &inputs).unwrap(),
            optimized.execute_step(&mut after, &inputs).unwrap()
        );
        assert_eq!(before, after);
    }
    let outputs = optimized
        .execute_outputs_positional(&[&[1., 2.], &[3., 4.], &[5., 6.]])
        .unwrap();
    assert_eq!(outputs, [vec![3., 4.], vec![4., 6.], vec![1., 2.]]);
}

// verifies: REQ-OPT-012
#[test]
fn folding_preserves_numeric_boundaries_and_duplicate_outputs() {
    use g0_ir::{ReferenceExecutor, TensorValue};
    let mut g = Graph::new("limits");
    let i = g
        .constant_i64("i", TensorType::new(DType::Int32, [1]), [i32::MAX as i64])
        .unwrap();
    let sum = g.add("sum", i, i).unwrap();
    let x = g
        .constant_f64(
            "x",
            TensorType::new(DType::Float64, [3]),
            [0., 1., f64::from_bits(1)],
        )
        .unwrap();
    let neg = g.neg("neg", x).unwrap();
    let zero = g
        .constant_f64("zero", TensorType::new(DType::Float64, [1]), [0.])
        .unwrap();
    let div = g.div("div", x, zero).unwrap();
    g.outputs = vec![neg, sum, div, neg];
    let result = optimize_with_options(&g, OptimizationOptions::all()).unwrap();
    assert_eq!(result.report.constants_folded, 2);
    for graph in [g, result.graph] {
        let out = ReferenceExecutor::new(graph)
            .unwrap()
            .execute_typed_outputs_positional(&[])
            .unwrap();
        let [TensorValue::F64(v), TensorValue::I64(n), TensorValue::F64(q), again] = out.as_slice()
        else {
            panic!("{out:?}")
        };
        assert_eq!(v[0].to_bits(), (-0f64).to_bits());
        assert_eq!(v, &[-0., -1., -f64::from_bits(1)]);
        assert_eq!(n, &[-2]);
        assert!(q[0].is_nan());
        assert_eq!(&q[1..], &[f64::INFINITY; 2]);
        assert_eq!(again, &out[0]);
    }
}
