use std::fs;

use g0_ir::{
    DType, ExecutorError, FileWeightResolver, Graph, ReferenceExecutor, TensorData, TensorType,
    TensorValue, WeightPackageBuilder, WeightStorageDType,
};

// verifies: REQ-NUM-014
// verifies: REQ-EXE-008
#[test]
fn executes_opset1_mlp_against_golden_values() {
    let mut graph = Graph::new("execution_mlp");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![1, 2]))
        .unwrap();
    let weights = graph
        .constant_f32(
            "weights",
            TensorType::new(DType::Float32, vec![2, 2]),
            vec![0.5, -0.25, 1.0, 0.5],
        )
        .unwrap();
    let bias = graph
        .constant_f32(
            "bias",
            TensorType::new(DType::Float32, vec![2]),
            vec![0.1, -0.2],
        )
        .unwrap();
    let linear = graph.matmul("linear", input, weights).unwrap();
    let biased = graph.add("biased", linear, bias).unwrap();
    let activated = graph.relu("activated", biased).unwrap();
    let output = graph.softmax("output", activated).unwrap();
    graph.set_output(output).unwrap();

    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(executor.output_shape(), &[1, 2]);
    let order = executor.topological_order();
    assert_eq!(order.len(), 7);
    for (position, id) in order.iter().enumerate() {
        let graph = executor.graph();
        for input in &graph.nodes[id.0].inputs {
            assert!(order[..position].contains(&graph.values[input.0].producer.unwrap()));
        }
    }

    let values = executor.execute(&[("input", &[1.0, 2.0])]).unwrap();
    assert_eq!(values.len(), 2);
    assert!((values[0] - 0.885_947_6).abs() < 1e-6);
    assert!((values[1] - 0.114_052_4).abs() < 1e-6);
    let repeated = executor.execute(&[("input", &[1.0, 2.0])]).unwrap();
    assert_eq!(repeated, values);
    assert_eq!(executor.topological_order(), order);
    assert_eq!(executor.topological_order().as_ptr(), order.as_ptr());
}

// verifies: REQ-EXE-001
#[test]
fn executes_named_and_positional_inputs_with_broadcasting() {
    let mut graph = Graph::new("broadcast_add");
    let left = graph
        .input("left", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let right = graph
        .input("right", TensorType::new(DType::Float32, vec![3]))
        .unwrap();
    let output = graph.add("output", left, right).unwrap();
    graph.set_output(output).unwrap();

    let executor = ReferenceExecutor::new(graph).unwrap();
    let named = executor
        .execute(&[("right", &[10.0, 20.0, 30.0]), ("left", &[1.0; 6])])
        .unwrap();
    assert_eq!(named, vec![11.0, 21.0, 31.0, 11.0, 21.0, 31.0]);

    let positional = executor
        .execute_positional(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[10.0, 20.0, 30.0]])
        .unwrap();
    assert_eq!(positional, vec![11.0, 22.0, 33.0, 14.0, 25.0, 36.0]);
}

// clarifies: REQ-OPS-010
#[test]
fn executes_transpose_and_reshape_without_changing_element_order_contract() {
    let mut graph = Graph::new("transpose");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let transposed = graph.transpose("transposed", input, vec![1, 0]).unwrap();
    let output = graph.reshape("output", transposed, vec![6]).unwrap();
    graph.set_output(output).unwrap();

    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(
        executor
            .execute(&[("input", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])])
            .unwrap(),
        vec![1.0, 4.0, 2.0, 5.0, 3.0, 6.0]
    );
}

// verifies: REQ-EXE-003
#[test]
fn reports_input_binding_errors() {
    let mut graph = Graph::new("input_errors");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    graph.set_output(input).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();

    assert!(matches!(
        executor.execute(&[("missing", &[1.0, 2.0])]),
        Err(ExecutorError::UnknownInput { name }) if name == "missing"
    ));
    assert!(matches!(
        executor.execute(&[("input", &[1.0])]),
        Err(ExecutorError::InputLengthMismatch {
            expected: 2,
            actual: 1,
            ..
        })
    ));
    assert!(matches!(
        executor.execute_positional(&[]),
        Err(ExecutorError::InputCountMismatch {
            expected: 1,
            actual: 0,
        })
    ));
}

// clarifies: REQ-OPS-030
#[test]
fn executes_identity_conv2d() {
    let mut graph = Graph::new("identity_conv2d");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![1, 1, 3, 3]))
        .unwrap();
    let kernel = graph
        .constant_f32(
            "kernel",
            TensorType::new(DType::Float32, vec![1, 1, 1, 1]),
            vec![1.0],
        )
        .unwrap();
    let output = graph
        .conv2d(
            "output",
            input,
            kernel,
            None,
            [1, 1],
            [0, 0, 0, 0],
            [1, 1],
            1,
        )
        .unwrap();
    graph.set_output(output).unwrap();

    let input = [1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 7.0, 8.0, 9.0];
    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(executor.execute(&[("input", &input)]).unwrap(), input);
}

// clarifies: REQ-OPS-011
// clarifies: REQ-OPS-012
// clarifies: REQ-OPS-013
#[test]
fn executes_opset2_elementwise_operations() {
    let mut graph = Graph::new("elementwise");
    let left = graph
        .input("left", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let right = graph
        .input("right", TensorType::new(DType::Float32, vec![3]))
        .unwrap();
    let output = graph.sub("output", left, right).unwrap();
    graph.set_output(output).unwrap();

    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(
        executor
            .execute_positional(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[10.0, 20.0, 30.0]])
            .unwrap(),
        vec![-9.0, -18.0, -27.0, -6.0, -15.0, -24.0]
    );

    let mut graph = Graph::new("mul_div");
    let left = graph
        .input("left", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let right = graph
        .input("right", TensorType::new(DType::Float32, vec![3]))
        .unwrap();
    let product = graph.mul("product", left, right).unwrap();
    let output = graph.div("output", product, right).unwrap();
    graph.set_output(output).unwrap();

    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(
        executor
            .execute_positional(&[&[1.0, 2.0, 3.0, 4.0, 5.0, 6.0], &[10.0, 20.0, 30.0]])
            .unwrap(),
        vec![1.0, 2.0, 3.0, 4.0, 5.0, 6.0]
    );
}

// clarifies: REQ-OPS-017
#[test]
fn executes_opset2_unary_activations() {
    let mut graph = Graph::new("unary");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![3]))
        .unwrap();
    let negated = graph.neg("negated", input).unwrap();
    let exponent = graph.exp("exponent", negated).unwrap();
    let output = graph.sqrt("output", exponent).unwrap();
    graph.set_output(output).unwrap();

    let executor = ReferenceExecutor::new(graph).unwrap();
    let values = executor.execute(&[("input", &[0.0, 1.0, 4.0])]).unwrap();
    assert!((values[0] - 1.0).abs() < 1e-6);
    assert!((values[1] - (-0.5f32).exp()).abs() < 1e-6);
    assert!((values[2] - (-2.0f32).exp()).abs() < 1e-6);

    let mut graph = Graph::new("gelu_silu");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![3]))
        .unwrap();
    let gelu = graph.gelu("gelu", input).unwrap();
    let output = graph.silu("output", gelu).unwrap();
    graph.set_output(output).unwrap();

    let executor = ReferenceExecutor::new(graph).unwrap();
    let values = executor.execute(&[("input", &[-1.0, 0.0, 1.0])]).unwrap();
    let gelu = |value: f32| {
        0.5 * value * (1.0 + (0.797_884_6 * (value + 0.044_715 * value.powi(3))).tanh())
    };
    let silu = |value: f32| value / (1.0 + (-value).exp());
    for (actual, input) in values.iter().zip([-1.0, 0.0, 1.0]) {
        let expected = silu(gelu(input));
        assert!((actual - expected).abs() < 1e-6);
    }
}

// clarifies: REQ-OPS-019
#[test]
fn executes_opset2_reductions_with_and_without_keepdims() {
    let mut graph = Graph::new("reduce_sum");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let output = graph.reduce_sum("output", input, vec![0], false).unwrap();
    graph.set_output(output).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(
        executor
            .execute(&[("input", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])])
            .unwrap(),
        vec![5.0, 7.0, 9.0]
    );

    let mut graph = Graph::new("reduce_mean");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let output = graph.reduce_mean("output", input, vec![-1], true).unwrap();
    graph.set_output(output).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(
        executor
            .execute(&[("input", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])])
            .unwrap(),
        vec![2.0, 5.0]
    );

    let mut graph = Graph::new("reduce_max");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let output = graph.reduce_max("output", input, vec![1], false).unwrap();
    graph.set_output(output).unwrap();
    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(
        executor
            .execute(&[("input", &[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])])
            .unwrap(),
        vec![3.0, 6.0]
    );
}

// verifies: REQ-EXE-007
// verifies: REQ-VAL-009
#[test]
fn resolves_external_float32_constants_at_execution_time() {
    let directory =
        std::env::temp_dir().join(format!("g0-ir-runtime-weights-{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let package = directory.join("weights.girw");
    let bytes = [1.5f32, -2.0]
        .into_iter()
        .flat_map(f32::to_le_bytes)
        .collect::<Vec<_>>();

    let mut package_builder = WeightPackageBuilder::new();
    package_builder
        .add("bias", WeightStorageDType::Float32, 2, bytes)
        .unwrap();
    let reference = package_builder.write_to(&package).unwrap().pop().unwrap();

    let mut graph = Graph::new("external_constant");
    let constant = graph
        .constant_external(
            "constant",
            TensorType::new(DType::Float32, vec![2]),
            reference,
        )
        .unwrap();
    graph.set_output(constant).unwrap();

    assert!(matches!(ReferenceExecutor::new(graph.clone()),
        Err(ExecutorError::ExternalResolverRequired {value}) if value == constant));
    struct Short;
    impl g0_ir::WeightResolver for Short {
        fn resolve(
            &self,
            _: &g0_ir::ExternalTensorData,
        ) -> Result<Vec<u8>, g0_ir::WeightPackageError> {
            Ok(vec![0; 7])
        }
    }
    assert!(
        matches!(g0_ir::backends::rust::emit_with_resolver(&graph, &Short),
        Err(g0_ir::BackendError::ExternalWeightResolution { value, message, .. })
        if value == constant && message.contains("7 bytes"))
    );
    let short = ReferenceExecutor::new_with_resolver(graph.clone(), Short).unwrap();
    assert!(
        matches!(short.execute(&[]), Err(ExecutorError::InvalidExternalData {value,..}) if value == constant)
    );
    let executor =
        ReferenceExecutor::new_with_resolver(graph, FileWeightResolver::new(&directory)).unwrap();
    assert_eq!(executor.execute(&[]).unwrap(), vec![1.5, -2.0]);

    fs::remove_dir_all(directory).unwrap();
    assert!(matches!(executor.execute(&[]),
        Err(ExecutorError::ExternalWeightResolution {value, ..}) if value == constant));
}

// verifies: REQ-EXE-007
#[test]
fn inline_constant_data_remains_owned_by_the_graph() {
    let mut graph = Graph::new("constant");
    let constant = graph
        .constant_f32(
            "constant",
            TensorType::new(DType::Float32, vec![1]),
            vec![3.0],
        )
        .unwrap();
    graph.set_output(constant).unwrap();
    assert!(matches!(
        graph.values[constant.0].data,
        Some(TensorData::Float32(_))
    ));

    let executor = ReferenceExecutor::new(graph).unwrap();
    assert_eq!(executor.execute(&[]).unwrap(), vec![3.0]);
}

// verifies: REQ-EXE-004
#[test]
fn executes_multi_output_graphs_and_emits_valid_rust() {
    let mut graph = Graph::new("multi_out");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let y = graph.relu("y", x).unwrap();
    let z = graph.neg("z", x).unwrap();
    graph.outputs = vec![y, z];

    let executor = ReferenceExecutor::new(graph.clone()).unwrap();
    assert_eq!(executor.output_shapes(), vec![&[2usize][..], &[2usize][..]]);
    assert!(matches!(
        executor.execute(&[("x", &[-1.0, 2.0])]),
        Err(ExecutorError::RequiresSingleOutput)
    ));

    let outputs = executor.execute_outputs(&[("x", &[-1.0, 2.0])]).unwrap();
    assert_eq!(outputs, vec![vec![0.0, 2.0], vec![1.0, -2.0]]);

    let rust_code = g0_ir::emitters::rust::emit_rust(&graph).unwrap();
    assert!(
        rust_code.contains("-> (Vec<f32>, Vec<f32>)"),
        "expected tuple return type in:\n{rust_code}"
    );
}

// verifies: REQ-QNT-004
// verifies: REQ-QNT-005
// verifies: REQ-QNT-006
#[test]
fn executes_linearly_quantized_int8_uint8_int4_uint4_weights() {
    use g0_ir::{
        LinearQuantization, QuantizationGranularity, QuantizationScheme, QuantizedStorageDType,
    };

    let directory =
        std::env::temp_dir().join(format!("g0-ir-runtime-quant-{}", std::process::id()));
    let _ = fs::remove_dir_all(&directory);
    fs::create_dir_all(&directory).unwrap();
    let package = directory.join("quant.girw");

    let mut pkg = WeightPackageBuilder::new();
    // 1. int8 symmetric per-tensor: [-2, 0, 3, -4] * 0.5 = [-1.0, 0.0, 1.5, -2.0]
    let int8_bytes: Vec<u8> = [-2i8, 0, 3, -4].into_iter().map(|v| v as u8).collect();
    pkg.add("w_i8", WeightStorageDType::Int8, 4, int8_bytes)
        .unwrap();

    // 2. uint8 affine per-channel (axis 0, shape [2, 2]):
    // ch 0: scale=0.5, zp=10 -> q=[10, 14] -> [0.0, 2.0]
    // ch 1: scale=0.25, zp=4 -> q=[0, 8] -> [-1.0, 1.0]
    pkg.add("w_u8", WeightStorageDType::UInt8, 4, vec![10u8, 14, 0, 8])
        .unwrap();

    // 3. int4 symmetric per-block (axis 1, block_size 2, shape [1, 4]):
    // block 0 (scale=0.5): q=[-8, 7] -> [-4.0, 3.5]
    // block 1 (scale=2.0): q=[-1, 2] -> [-2.0, 4.0]
    // low nibble first: byte 0 = (-8 & 0x0f) | ((7 & 0x0f) << 4) = 0x08 | 0x70 = 0x78
    //                   byte 1 = (-1 & 0x0f) | ((2 & 0x0f) << 4) = 0x0f | 0x20 = 0x2f
    pkg.add("w_i4", WeightStorageDType::Int4, 4, vec![0x78u8, 0x2f])
        .unwrap();

    // 4. uint4 affine per-tensor with odd element_count = 3:
    // scale=1.0, zp=8 -> q=[8, 15, 0] -> [0.0, 7.0, -8.0]
    // byte 0 = 8 | (15 << 4) = 0xf8, byte 1 = 0 | (0 << 4) = 0x00
    pkg.add("w_u4", WeightStorageDType::UInt4, 3, vec![0xf8u8, 0x00])
        .unwrap();
    pkg.add("ones", WeightStorageDType::Int8, 6, [1; 6])
        .unwrap();

    let refs = pkg.write_to(&package).unwrap();

    let mut graph = Graph::new("quant_exec");
    graph.opset_version = 2;

    let t_i8 =
        TensorType::new(DType::Float32, vec![4]).with_quantization_spec(LinearQuantization {
            storage_dtype: QuantizedStorageDType::Int8,
            scheme: QuantizationScheme::Symmetric,
            granularity: QuantizationGranularity::PerTensor,
            scales: vec![0.5],
            zero_points: None,
        });
    let c_i8 = graph
        .constant_external("w_i8", t_i8, refs[0].clone())
        .unwrap();

    let t_u8 =
        TensorType::new(DType::Float32, vec![2, 2]).with_quantization_spec(LinearQuantization {
            storage_dtype: QuantizedStorageDType::UInt8,
            scheme: QuantizationScheme::Affine,
            granularity: QuantizationGranularity::PerChannel { axis: 0 },
            scales: vec![0.5, 0.25],
            zero_points: Some(vec![10, 4]),
        });
    let c_u8 = graph
        .constant_external("w_u8", t_u8, refs[1].clone())
        .unwrap();

    let t_i4 =
        TensorType::new(DType::Float32, vec![1, 4]).with_quantization_spec(LinearQuantization {
            storage_dtype: QuantizedStorageDType::Int4,
            scheme: QuantizationScheme::Symmetric,
            granularity: QuantizationGranularity::PerBlock {
                axis: 1,
                block_size: 2,
            },
            scales: vec![0.5, 2.0],
            zero_points: None,
        });
    let c_i4 = graph
        .constant_external("w_i4", t_i4, refs[2].clone())
        .unwrap();

    let t_u4 =
        TensorType::new(DType::Float32, vec![3]).with_quantization_spec(LinearQuantization {
            storage_dtype: QuantizedStorageDType::UInt4,
            scheme: QuantizationScheme::Affine,
            granularity: QuantizationGranularity::PerTensor,
            scales: vec![1.0],
            zero_points: Some(vec![8]),
        });
    let c_u4 = graph
        .constant_external("w_u4", t_u4, refs[3].clone())
        .unwrap();

    graph.outputs = vec![c_i8, c_u8, c_i4, c_u4];
    for (name, dtype, scales) in [
        ("blocks", DType::Float32, vec![1., 2., 3., 4.]),
        ("half", DType::Float16, vec![0.1; 4]),
        ("bf", DType::BFloat16, vec![0.1; 4]),
    ] {
        let tensor = TensorType::new(dtype, [3, 2]).with_quantization_spec(LinearQuantization {
            storage_dtype: QuantizedStorageDType::Int8,
            scheme: QuantizationScheme::Symmetric,
            granularity: QuantizationGranularity::PerBlock {
                axis: 0,
                block_size: 2,
            },
            scales,
            zero_points: None,
        });
        let output = graph
            .constant_external(name, tensor, refs[4].clone())
            .unwrap();
        graph.outputs.push(output);
    }

    let executor =
        ReferenceExecutor::new_with_resolver(graph, FileWeightResolver::new(&directory)).unwrap();
    let outputs = executor.execute_outputs(&[]).unwrap();
    assert_eq!(outputs[0], vec![-1.0, 0.0, 1.5, -2.0]);
    assert_eq!(outputs[1], vec![0.0, 2.0, -1.0, 1.0]);
    assert_eq!(outputs[2], vec![-4.0, 3.5, -2.0, 4.0]);
    assert_eq!(outputs[3], vec![0.0, 7.0, -8.0]);
    assert_eq!(outputs[4], [1., 2., 1., 2., 3., 4.]);
    assert_eq!(outputs[5], [0.099975586; 6]);
    assert_eq!(outputs[6], [0.100097656; 6]);

    fs::remove_dir_all(directory).unwrap();
}

// clarifies: REQ-CLI-004
#[test]
fn cli_run_executes_graph_with_custom_inputs() {
    let mut graph = Graph::new("cli_run_test");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let y = graph.relu("y", x).unwrap();
    graph.set_output(y).unwrap();
    let json_text = g0_ir::serialization::json::to_json(&graph);

    let output = g0_ir::cli::run_with_loader(
        &[
            "run".to_string(),
            "test.json".to_string(),
            "--input".to_string(),
            "x=-3.5,4.25".to_string(),
        ],
        |_| Ok(json_text.clone()),
    )
    .unwrap();
    assert_eq!(output, "y (float32 [2]): [0, 4.25]\n");
}

// verifies: REQ-EXE-005
#[test]
fn last_use_keeps_branches_and_duplicate_outputs_alive() {
    let mut graph = Graph::new("last_use");
    let x = graph
        .input("x", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let a = graph.neg("a", x).unwrap();
    let b = graph.relu("b", a).unwrap();
    let c = graph.add("c", a, a).unwrap();
    let d = graph.relu("d", c).unwrap();
    graph.set_output(b).unwrap();
    graph.set_output(d).unwrap();
    graph.outputs.push(b);
    let executor = ReferenceExecutor::new(graph).unwrap();
    for _ in 0..2 {
        assert_eq!(
            executor.execute_outputs_positional(&[&[-2., 3.]]).unwrap(),
            [vec![2., 0.], vec![4., 0.], vec![2., 0.]]
        );
    }
}

// verifies: REQ-EXE-002
// verifies: REQ-EXE-003
// verifies: REQ-EXE-004
#[test]
fn typed_bindings_preserve_inputs_and_output_positions() {
    let mut g = Graph::new("ports");
    let x = g.input("x", TensorType::new(DType::Int32, [2])).unwrap();
    let b = g.input("b", TensorType::new(DType::Bool, [])).unwrap();
    let y = g.logical_not("y", b).unwrap();
    g.outputs = vec![y, x, b, x];
    let e = ReferenceExecutor::new(g).unwrap();
    let named = [
        ("b", TensorValue::Bool(vec![true])),
        ("x", TensorValue::I64(vec![7, -2])),
    ];
    let positional = [named[1].1.clone(), named[0].1.clone()];
    let expected = [
        TensorValue::Bool(vec![false]),
        positional[0].clone(),
        positional[1].clone(),
        positional[0].clone(),
    ];
    assert_eq!(e.output_shape(), &[] as &[usize]);
    assert_eq!(e.output_shapes(), [&[][..], &[2], &[], &[2]]);
    assert_eq!(e.execute_typed_outputs(&named).unwrap(), expected);
    assert_eq!(
        e.execute_typed_outputs_positional(&positional).unwrap(),
        expected
    );
    assert_eq!(
        e.execute_typed(&named),
        Err(ExecutorError::RequiresSingleOutput)
    );
    assert_eq!(
        e.execute_outputs_positional(&[&[7., -2.], &[-3.]]).unwrap(),
        [vec![0.], vec![7., -2.], vec![1.], vec![7., -2.]]
    );
    assert_eq!(
        e.execute_typed_outputs(&[named[0].clone(), named[0].clone()]),
        Err(ExecutorError::MissingInput {
            value: x,
            name: Some("x".into())
        })
    );
    for bad in [
        TensorValue::I64(vec![i32::MAX as i64 + 1, 0]),
        TensorValue::F32(vec![7., -2.]),
    ] {
        assert_eq!(
            e.execute_typed_outputs_positional(&[bad, positional[1].clone()]),
            Err(ExecutorError::InputDTypeMismatch {
                value: x,
                expected: DType::Int32
            })
        );
    }
    assert_eq!(e.execute_typed_outputs(&named).unwrap(), expected);
}

// verifies: REQ-EXE-006
#[test]
fn construction_rejects_non_executable_graphs() {
    let mut g = Graph::new("profile");
    assert!(matches!(
        ReferenceExecutor::new(g.clone()),
        Err(ExecutorError::RequiresSingleOutput)
    ));
    let x = g
        .constant("x", TensorType::new(DType::Float32, []))
        .unwrap();
    g.set_output(x).unwrap();
    g.validate().unwrap();
    assert!(
        matches!(ReferenceExecutor::new(g.clone()), Err(ExecutorError::MissingConstantData{value}) if value==x)
    );
    g.values[x.0].tensor.dtype = DType::UInt8;
    assert!(
        matches!(ReferenceExecutor::new(g.clone()), Err(ExecutorError::UnsupportedDType{value,..}) if value==x)
    );
    // Exercise the legacy public constructor deliberately.
    #[allow(deprecated)]
    let legacy = TensorType::new(DType::Float32, []).with_quantization("legacy");
    g.values[x.0].tensor = legacy;
    assert!(
        matches!(ReferenceExecutor::new(g), Err(ExecutorError::UnsupportedQuantization{value}) if value==x)
    );
}

// verifies: REQ-NUM-008
#[test]
fn casts_handle_nonfinite_values_and_signed_zero() {
    let mut g = Graph::new("extremes");
    let x = g.input("x", TensorType::new(DType::Float32, [5])).unwrap();
    let i = g.cast("i", x, DType::Int64).unwrap();
    let b = g.cast("b", x, DType::Bool).unwrap();
    g.outputs = vec![i, b];
    let input = TensorValue::F32(vec![f32::NEG_INFINITY, -0., f32::NAN, f32::INFINITY, -1.75]);
    assert_eq!(
        ReferenceExecutor::new(g)
            .unwrap()
            .execute_typed_outputs_positional(&[input])
            .unwrap(),
        [
            TensorValue::I64(vec![i64::MIN, 0, 0, i64::MAX, -1]),
            TensorValue::Bool(vec![true, false, true, true, true])
        ]
    );
}

// verifies: REQ-NUM-011
#[test]
fn empty_reductions_distinguish_sum_from_undefined_results() {
    use g0_ir::{Operation::*, ValidationError};
    for shape in [[2, 0], [0, 0]] {
        for op in [ReduceSum, ReduceMean, ReduceMin, ReduceMax] {
            let mut g = Graph::new("empty");
            let x = g
                .input("x", TensorType::new(DType::Float32, shape))
                .unwrap();
            let y = match op {
                ReduceSum => g.reduce_sum("y", x, [1], false),
                ReduceMean => g.reduce_mean("y", x, [1], false),
                ReduceMax => g.reduce_max("y", x, [1], false),
                _ => g.reduce_min("y", x, [1], false),
            }
            .unwrap();
            g.set_output(y).unwrap();
            if op == ReduceSum || shape[0] == 0 {
                g.validate().unwrap();
                assert_eq!(
                    ReferenceExecutor::new(g.clone())
                        .unwrap()
                        .execute_positional(&[&[]])
                        .unwrap(),
                    vec![0.; shape[0]]
                );
                assert!(g0_ir::backends::rust::emit(&g).is_ok());
                assert!(g0_ir::backends::rust::emit_unoptimized(&g).is_ok());
            } else {
                assert!(
                    matches!(g.validate(), Err(ValidationError::InvalidAttribute { name, .. }) if name == "axes")
                );
                assert!(matches!(
                    ReferenceExecutor::new(g.clone()),
                    Err(ExecutorError::Validation(
                        ValidationError::InvalidAttribute { .. }
                    ))
                ));
                assert!(g0_ir::backends::rust::emit(&g).is_err());
                assert!(g0_ir::backends::rust::emit_unoptimized(&g).is_err());
            }
        }
    }
}

// verifies: REQ-NUM-012
#[test]
fn extrema_reductions_skip_nan() {
    let mut g = Graph::new("extrema");
    let x = g.input("x", TensorType::new(DType::Float32, [4])).unwrap();
    let lo = g.reduce_min("lo", x, [0], false).unwrap();
    let hi = g.reduce_max("hi", x, [0], false).unwrap();
    g.outputs = vec![lo, hi];
    assert_eq!(
        ReferenceExecutor::new(g)
            .unwrap()
            .execute_outputs_positional(&[&[f32::NAN, 3., -4., f32::NAN]])
            .unwrap(),
        [vec![-4.], vec![3.]]
    );
}
