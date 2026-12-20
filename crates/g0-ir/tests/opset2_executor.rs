use g0_ir::{
    optimize_with_options, AttributeValue, DType, ExecutorError, Graph, OptimizationOptions,
    ReferenceExecutor, TensorType, TensorValue,
};

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

fn run(graph: Graph, inputs: &[&[f32]]) -> Vec<f32> {
    ReferenceExecutor::new(graph)
        .unwrap()
        .execute_positional(inputs)
        .unwrap()
}

fn assert_close(actual: &[f32], expected: &[f32]) {
    assert_eq!(actual.len(), expected.len(), "{actual:?} vs {expected:?}");
    for (index, (actual, expected)) in actual.iter().zip(expected).enumerate() {
        assert!(
            (actual - expected).abs() < 1e-5,
            "index {index}: {actual} vs {expected}"
        );
    }
}

// verifies: REQ-OPS-058
#[test]
fn executes_batched_matmul_with_broadcast_batch() {
    let mut graph = Graph::new("batched_matmul");
    let left = graph.input("left", f32_tensor(&[2, 1, 2])).unwrap();
    let right = graph.input("right", f32_tensor(&[2, 1])).unwrap();
    let output = graph.matmul("output", left, right).unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(graph.opset_version, 2);
    assert_eq!(graph.tensor(output).unwrap().shape, [2, 1, 1]);
    graph.opset_version = 1;
    assert!(matches!(
        graph.validate(),
        Err(g0_ir::ValidationError::InvalidMatMul { .. })
    ));
    graph.opset_version = 2;

    let values = run(graph, &[&[1.0, 2.0, 3.0, 4.0], &[1.0, 1.0]]);
    assert_eq!(values, [3.0, 7.0]);
}

// clarifies: REQ-OPS-008
#[test]
fn executes_softmax_on_a_leading_axis() {
    let mut graph = Graph::new("softmax_axis0");
    let input = graph.input("input", f32_tensor(&[2, 2])).unwrap();
    let output = graph.softmax_with_axis("output", input, 0).unwrap();
    graph.set_output(output).unwrap();

    let values = run(graph, &[&[0.0, 1.0, 0.0, 3.0]]);
    let e2 = (2.0f32).exp();
    assert_close(&values, &[0.5, 1.0 / (1.0 + e2), 0.5, e2 / (1.0 + e2)]);
}

// clarifies: REQ-OPS-024
#[test]
fn executes_shape_operations() {
    let mut graph = Graph::new("concat");
    let left = graph.input("left", f32_tensor(&[2, 1])).unwrap();
    let right = graph.input("right", f32_tensor(&[2, 2])).unwrap();
    let output = graph.concat("output", vec![left, right], 1).unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(
        run(graph, &[&[1.0, 2.0], &[3.0, 4.0, 5.0, 6.0]]),
        [1.0, 3.0, 4.0, 2.0, 5.0, 6.0]
    );

    let mut graph = Graph::new("slice");
    let input = graph.input("input", f32_tensor(&[1, 5])).unwrap();
    let output = graph
        .slice(
            "output",
            input,
            vec![1],
            vec![5],
            Some(vec![1]),
            Some(vec![2]),
        )
        .unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[0.0, 1.0, 2.0, 3.0, 4.0]]), [1.0, 3.0]);

    let mut graph = Graph::new("reverse_slice");
    let input = graph.input("input", f32_tensor(&[5])).unwrap();
    let output = graph
        .slice("output", input, vec![-1], vec![-6], None, Some(vec![-2]))
        .unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[0.0, 1.0, 2.0, 3.0, 4.0]]), [4.0, 2.0, 0.0]);

    let mut graph = Graph::new("expand");
    let input = graph.input("input", f32_tensor(&[1, 2])).unwrap();
    let output = graph.expand("output", input, vec![2, 2]).unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[1.0, 2.0]]), [1.0, 2.0, 1.0, 2.0]);

    let mut graph = Graph::new("squeeze_unsqueeze");
    let input = graph.input("input", f32_tensor(&[1, 3])).unwrap();
    let squeezed = graph.squeeze("squeezed", input, vec![0]).unwrap();
    let output = graph.unsqueeze("output", squeezed, vec![1]).unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[1.0, 2.0, 3.0]]), [1.0, 2.0, 3.0]);

    let mut graph = Graph::new("pad");
    let input = graph.input("input", f32_tensor(&[2])).unwrap();
    let output = graph.pad("output", input, vec![1, 2], 9.0).unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[1.0, 2.0]]), [9.0, 1.0, 2.0, 9.0, 9.0]);
}

// verifies: REQ-NUM-013
// verifies: REQ-EXE-003
#[test]
fn executes_gather_with_typed_integer_indices() {
    let mut graph = Graph::new("gather");
    let data = graph.input("data", f32_tensor(&[3, 2])).unwrap();
    let indices = graph
        .input("indices", TensorType::new(DType::Int64, vec![2]))
        .unwrap();
    let output = graph.gather("output", data, indices, 0).unwrap();
    graph.set_output(output).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();

    let data = TensorValue::F32(vec![0.0, 1.0, 2.0, 3.0, 4.0, 5.0]);
    assert_eq!(
        executor
            .execute_typed_positional(&[data.clone(), TensorValue::I64(vec![2, -3])])
            .unwrap(),
        TensorValue::F32(vec![4.0, 5.0, 0.0, 1.0])
    );
    assert!(matches!(
        executor.execute_typed_positional(&[data.clone(), TensorValue::I64(vec![3, 0])]),
        Err(ExecutorError::InvalidIndices { .. })
    ));
    assert!(matches!(
        executor.execute_typed_positional(&[data.clone(), TensorValue::I64(vec![-4, 0])]),
        Err(ExecutorError::InvalidIndices { .. })
    ));
    assert!(matches!(
        executor.execute_typed_positional(&[data, TensorValue::F32(vec![0.0, 1.0])]),
        Err(ExecutorError::InputDTypeMismatch { .. })
    ));

    // The f32 convenience API converts integral values and rejects others.
    let floats = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0];
    assert_eq!(
        executor
            .execute_positional(&[&floats, &[2.0, -3.0]])
            .unwrap(),
        [4.0, 5.0, 0.0, 1.0]
    );
    assert!(matches!(
        executor.execute_positional(&[&floats, &[0.5, 0.0]]),
        Err(ExecutorError::InputDTypeMismatch { .. })
    ));
}

// verifies: REQ-NUM-007
#[test]
fn moves_and_computes_integer_and_boolean_tensors() {
    let mut graph = Graph::new("typed_movement");
    let ids = graph
        .input("ids", TensorType::new(DType::Int64, vec![2, 3]))
        .unwrap();
    let offset = graph
        .constant_i64(
            "offset",
            TensorType::new(DType::Int64, vec![3]),
            vec![10, 20, 30],
        )
        .unwrap();
    let shifted = graph.add("shifted", ids, offset).unwrap();
    let scaled = graph.mul("scaled", shifted, shifted).unwrap();
    let transposed = graph.transpose("transposed", scaled, vec![1, 0]).unwrap();
    let sliced = graph
        .slice("sliced", transposed, vec![1], vec![3], Some(vec![0]), None)
        .unwrap();
    let flat = graph.reshape("flat", sliced, vec![4]).unwrap();
    let joined = graph.concat("joined", vec![flat, flat], 0).unwrap();
    graph.set_output(joined).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();
    let output = executor
        .execute_typed(&[("ids", TensorValue::I64(vec![0, 1, 2, 3, 4, 5]))])
        .unwrap();
    // shifted = [[10,21,32],[13,24,35]], squared, transposed rows 1..3.
    let expected = vec![441, 576, 1024, 1225];
    assert_eq!(
        output,
        TensorValue::I64(expected.iter().chain(&expected).copied().collect())
    );

    let mut graph = Graph::new("typed_where");
    let mask = graph
        .input("mask", TensorType::new(DType::Bool, vec![2, 1]))
        .unwrap();
    let padded = graph.pad("padded", mask, vec![0, 0, 0, 1], 0.0).unwrap();
    let scores = graph.input("scores", f32_tensor(&[2, 2])).unwrap();
    let floor = graph
        .constant_f32("floor", f32_tensor(&[1]), vec![-1e9])
        .unwrap();
    let output = graph.where_select("output", padded, scores, floor).unwrap();
    graph.set_output(output).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(
        executor
            .execute_typed(&[
                ("mask", TensorValue::Bool(vec![true, false])),
                ("scores", TensorValue::F32(vec![1.0, 2.0, 3.0, 4.0])),
            ])
            .unwrap(),
        TensorValue::F32(vec![1.0, -1e9, -1e9, -1e9])
    );
}

// verifies: REQ-EXE-006
#[test]
fn rejects_float_arithmetic_on_integer_values() {
    let mut graph = Graph::new("integer_exp");
    let input = graph
        .input("input", TensorType::new(DType::Int64, vec![2]))
        .unwrap();
    let output = graph.exp("output", input).unwrap();
    graph.set_output(output).unwrap();
    assert!(matches!(
        ReferenceExecutor::new(graph),
        Err(ExecutorError::UnsupportedDType { .. })
    ));
}

// clarifies: REQ-OPS-029
#[test]
fn executes_where_with_encoded_boolean_condition() {
    let mut graph = Graph::new("where");
    let condition = graph
        .input("condition", TensorType::new(DType::Bool, vec![2]))
        .unwrap();
    let on_true = graph.input("on_true", f32_tensor(&[2])).unwrap();
    let on_false = graph.input("on_false", f32_tensor(&[1])).unwrap();
    let output = graph
        .where_select("output", condition, on_true, on_false)
        .unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[1.0, 0.0], &[1.0, 2.0], &[7.0]]), [1.0, 7.0]);
}

// clarifies: REQ-OPS-030
#[test]
fn executes_conv2d_with_bias_and_groups() {
    let mut graph = Graph::new("conv");
    let input = graph.input("input", f32_tensor(&[1, 1, 3, 3])).unwrap();
    let weights = graph
        .constant_f32("weights", f32_tensor(&[1, 1, 2, 2]), vec![1.0; 4])
        .unwrap();
    let bias = graph
        .constant_f32("bias", f32_tensor(&[1]), vec![1.0])
        .unwrap();
    let output = graph
        .conv2d(
            "output",
            input,
            weights,
            Some(bias),
            [1, 1],
            [0, 0, 0, 0],
            [1, 1],
            1,
        )
        .unwrap();
    graph.set_output(output).unwrap();
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    assert_eq!(run(graph, &[&input]), [13.0, 17.0, 25.0, 29.0]);

    let mut graph = Graph::new("strided_padded_conv");
    let input = graph.input("input", f32_tensor(&[1, 1, 3, 3])).unwrap();
    let weights = graph
        .constant_f32("weights", f32_tensor(&[1, 1, 3, 3]), vec![1.0; 9])
        .unwrap();
    let output = graph
        .conv2d(
            "output",
            input,
            weights,
            None,
            [2, 2],
            [1, 1, 1, 1],
            [1, 1],
            1,
        )
        .unwrap();
    graph.set_output(output).unwrap();
    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    assert_eq!(run(graph, &[&input]), [12.0, 16.0, 24.0, 28.0]);

    let mut graph = Graph::new("grouped_conv");
    let input = graph.input("input", f32_tensor(&[1, 2, 1, 1])).unwrap();
    let weights = graph
        .constant_f32("weights", f32_tensor(&[2, 1, 1, 1]), vec![10.0, 100.0])
        .unwrap();
    let output = graph
        .conv2d(
            "output",
            input,
            weights,
            None,
            [1, 1],
            [0, 0, 0, 0],
            [1, 1],
            2,
        )
        .unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[2.0, 3.0]]), [20.0, 300.0]);
}

// verifies: REQ-OPS-031
// verifies: REQ-OPS-032
#[test]
fn executes_pooling_with_padding_modes() {
    let mut graph = Graph::new("max_pool");
    let input = graph.input("input", f32_tensor(&[1, 1, 2, 2])).unwrap();
    let output = graph
        .max_pool2d("output", input, [2, 2], [2, 2], [0, 0, 0, 0])
        .unwrap();
    graph.set_output(output).unwrap();
    assert_eq!(run(graph, &[&[1.0, 5.0, 3.0, 2.0]]), [5.0]);

    let build_average = |include_pad: bool| {
        let mut graph = Graph::new("average_pool");
        let input = graph.input("input", f32_tensor(&[1, 1, 2, 2])).unwrap();
        let output = graph
            .average_pool2d("output", input, [2, 2], [1, 1], [1, 1, 0, 0])
            .unwrap();
        graph.set_output(output).unwrap();
        if include_pad {
            graph
                .nodes
                .last_mut()
                .unwrap()
                .attributes
                .insert("count_include_pad".to_string(), AttributeValue::Bool(true));
        }
        graph
    };
    let input = [1.0, 2.0, 3.0, 4.0];
    let profile = g0_ir::backends::rust::capabilities().with_limits(
        g0_ir::Operation::AveragePool2D,
        g0_ir::OperationLimits::new()
            .with_allowed("count_include_pad", [AttributeValue::Bool(false)]),
    );
    profile.check(&build_average(false)).unwrap();
    assert!(profile
        .check(&build_average(true))
        .unwrap_err()
        .to_string()
        .contains("count_include_pad"));
    assert_close(&run(build_average(false), &[&input]), &[1.0, 1.5, 2.0, 2.5]);
    assert_close(
        &run(build_average(true), &[&input]),
        &[0.25, 0.75, 1.0, 2.5],
    );
}

// verifies: REQ-OPS-033
// verifies: REQ-OPS-034
// verifies: REQ-OPS-035
#[test]
fn executes_normalizations() {
    let mut graph = Graph::new("batch_norm");
    let input = graph.input("input", f32_tensor(&[1, 2, 1, 1])).unwrap();
    let scale = graph
        .constant_f32("scale", f32_tensor(&[2]), vec![2.0, 1.0])
        .unwrap();
    let bias = graph
        .constant_f32("bias", f32_tensor(&[2]), vec![0.0, 1.0])
        .unwrap();
    let mean = graph
        .constant_f32("mean", f32_tensor(&[2]), vec![1.0, 0.0])
        .unwrap();
    let variance = graph
        .constant_f32("variance", f32_tensor(&[2]), vec![3.0, 0.0])
        .unwrap();
    let output = graph
        .batch_norm2d("output", input, scale, bias, mean, variance, 1.0)
        .unwrap();
    graph.set_output(output).unwrap();
    assert_close(&run(graph, &[&[3.0, 2.0]]), &[2.0, 3.0]);

    let epsilon = 1e-5;
    let mut graph = Graph::new("layer_norm");
    let input = graph.input("input", f32_tensor(&[2, 2])).unwrap();
    let scale = graph
        .constant_f32("scale", f32_tensor(&[2]), vec![2.0, 1.0])
        .unwrap();
    let bias = graph
        .constant_f32("bias", f32_tensor(&[2]), vec![0.5, 0.0])
        .unwrap();
    let output = graph
        .layer_norm("output", input, vec![2], epsilon, Some(scale), Some(bias))
        .unwrap();
    graph.set_output(output).unwrap();
    // Each row [a, b] normalizes to [-1, 1] scaled by |a-b|/2 / sqrt(var + eps).
    let factor = 1.0 / (1.0 + epsilon as f32).sqrt();
    assert_close(
        &run(graph, &[&[1.0, 3.0, 5.0, 3.0]]),
        &[-2.0 * factor + 0.5, factor, 2.0 * factor + 0.5, -factor],
    );

    let mut graph = Graph::new("rms_norm");
    let input = graph.input("input", f32_tensor(&[1, 2])).unwrap();
    let output = graph
        .rms_norm("output", input, vec![2], epsilon, None)
        .unwrap();
    graph.set_output(output).unwrap();
    let rms = (12.5f32 + epsilon as f32).sqrt();
    assert_close(&run(graph, &[&[3.0, 4.0]]), &[3.0 / rms, 4.0 / rms]);
}

// clarifies: REQ-OPT-006
#[test]
fn optimizer_folds_opset2_constant_subgraphs_with_executor_numerics() {
    let mut graph = Graph::new("fold_conv");
    let input = graph.input("input", f32_tensor(&[1, 1, 1, 1])).unwrap();
    let image = graph
        .constant_f32("image", f32_tensor(&[1, 1, 2, 2]), vec![1.0, 2.0, 3.0, 4.0])
        .unwrap();
    let weights = graph
        .constant_f32("weights", f32_tensor(&[1, 1, 2, 2]), vec![1.0; 4])
        .unwrap();
    let convolved = graph
        .conv2d(
            "convolved",
            image,
            weights,
            None,
            [1, 1],
            [0, 0, 0, 0],
            [1, 1],
            1,
        )
        .unwrap();
    let output = graph.add("output", convolved, input).unwrap();
    graph.set_output(output).unwrap();

    let expected = run(graph.clone(), &[&[0.5]]);
    let result = optimize_with_options(&graph, OptimizationOptions::all()).unwrap();
    assert_eq!(result.report.constants_folded, 1);
    assert_eq!(run(result.graph, &[&[0.5]]), expected);
    assert_eq!(expected, [10.5]);
}

// verifies: REQ-OPS-059
#[test]
fn oversized_windows_fail_before_shape_subtraction() {
    let mut g = Graph::new("windows");
    let x = g.input("x", f32_tensor(&[1, 1, 2, 2])).unwrap();
    let w = g.input("w", f32_tensor(&[1, 1, 2, 2])).unwrap();
    assert!(g
        .conv2d("wide", x, w, None, [1; 2], [0; 4], [2; 2], 1)
        .is_err());
    for average in [false, true] {
        let pool = |graph: &mut Graph, kernel| {
            if average {
                graph.average_pool2d("avg", x, kernel, [1; 2], [0; 4])
            } else {
                graph.max_pool2d("max", x, kernel, [1; 2], [0; 4])
            }
        };
        let mut edited = g.clone();
        let out = pool(&mut edited, [2; 2]).unwrap();
        edited.set_output(out).unwrap();
        edited.validate().unwrap();
        for kernel in [[3, 2], [2, 3]] {
            assert!(pool(&mut g, kernel).is_err());
            edited.nodes.last_mut().unwrap().attributes.insert(
                "kernel".into(),
                AttributeValue::Ints(kernel.map(|k| k as i64).to_vec()),
            );
            assert!(matches!(
                edited.validate(),
                Err(g0_ir::ValidationError::InvalidAttribute { .. })
            ));
        }
    }
    let y = g
        .conv2d("fit", x, w, None, [1; 2], [0; 4], [1; 2], 1)
        .unwrap();
    g.set_output(y).unwrap();
    g.validate().unwrap();
    g.nodes
        .last_mut()
        .unwrap()
        .attributes
        .insert("dilations".into(), AttributeValue::Ints(vec![1, 2]));
    assert!(matches!(
        g.validate(),
        Err(g0_ir::ValidationError::InvalidAttribute { .. })
    ));
}

// verifies: REQ-OPS-060
#[test]
fn output_channels_must_split_evenly_between_groups() {
    let mut g = Graph::new("groups");
    let x = g.input("x", f32_tensor(&[1, 4, 2, 2])).unwrap();
    let w = g.input("w", f32_tensor(&[4, 2, 1, 1])).unwrap();
    let y = g
        .conv2d("ok", x, w, None, [1; 2], [0; 4], [1; 2], 2)
        .unwrap();
    g.set_output(y).unwrap();
    g.validate().unwrap();
    g.values[w.0].tensor.shape[0] = 3;
    g.values[y.0].tensor.shape[1] = 3;
    assert!(matches!(
        g.validate(),
        Err(g0_ir::ValidationError::InvalidAttribute { .. })
    ));
}

// verifies: REQ-OPS-061
#[test]
fn reverse_slice_handles_the_minimum_signed_step() {
    let mut g = Graph::new("reverse");
    let x = g.input("x", f32_tensor(&[3])).unwrap();
    let y = g
        .slice("last", x, [-1], [i64::MIN], None, Some(vec![i64::MIN]))
        .unwrap();
    assert_eq!(g.tensor(y).unwrap().shape, [1]);
    g.set_output(y).unwrap();
    assert_eq!(run(g, &[&[1., 2., 3.]]), [3.]);
}

// verifies: REQ-OPS-022
// verifies: REQ-OPS-028
#[test]
fn concat_and_pad_reject_shape_overflow_in_builders_and_edited_graphs() {
    use g0_ir::{AttributeValue, Operation, ValidationError};
    use std::collections::BTreeMap;
    let size = isize::MAX as usize;
    for op in [Operation::Concat, Operation::Pad] {
        let mut graph = Graph::new("overflow");
        let x = graph
            .input("x", TensorType::new(DType::Bool, [size]))
            .unwrap();
        let before = graph.clone();
        let result = if op == Operation::Concat {
            graph.concat("overflow", [x, x, x], 0)
        } else {
            graph.pad("overflow", x, [size, 2], 0.)
        };
        assert!(result.is_err());
        assert_eq!(graph, before);
        let (inputs, attrs) = if op == Operation::Concat {
            (
                vec![x, x, x],
                BTreeMap::from([("axis".into(), AttributeValue::Int(0))]),
            )
        } else {
            (
                vec![x],
                BTreeMap::from([("pads".into(), AttributeValue::Ints(vec![size as i64, 2]))]),
            )
        };
        let y = graph
            .operation(
                "edited",
                op,
                inputs,
                TensorType::new(DType::Bool, [0]),
                attrs,
            )
            .unwrap();
        graph.set_output(y).unwrap();
        assert!(matches!(
            graph.validate(),
            Err(ValidationError::InvalidAttribute { .. })
        ));
    }
}
