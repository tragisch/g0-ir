use g0_ir::{
    prepare, Capabilities, DType, ExternalTensorData, Graph, LinearQuantization, Operation,
    QuantizationGranularity, QuantizationScheme, QuantizedStorageDType, TensorType,
    WeightStorageDType,
};

fn sample_capabilities() -> Capabilities {
    Capabilities::from_profile_json(include_str!("fixtures/sample.profile.json")).unwrap()
}

// verifies: REQ-MEM-010
#[test]
fn prepare_returns_an_optimized_execution_plan() {
    let mut graph = Graph::new("execution_plan");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let identity = graph.reshape("identity", input, vec![2, 3]).unwrap();
    let dead = graph.relu("dead", input).unwrap();
    graph.set_output(identity).unwrap();

    let plan = prepare(&graph, &sample_capabilities()).unwrap();

    assert_eq!(plan.graph().nodes.len(), 1);
    assert_eq!(plan.execution_order(), &[g0_ir::NodeId(0)]);
    assert_eq!(plan.graph().outputs, plan.graph().inputs);
    let memory = plan.memory_plan();
    assert_eq!(memory.tensors.len(), 1);
    assert_eq!(memory.tensors[0].bytes, 24);
    assert_eq!(memory.tensors[0].lifetime.last, 1);
    assert!(memory.slots.is_empty());

    graph.outputs = vec![dead];
    let plan = prepare(&graph, &sample_capabilities()).unwrap();
    let memory = plan.memory_plan();
    let output = plan.graph().outputs[0];
    assert_eq!(output, g0_ir::ValueId(1));
    assert_eq!(memory.tensors.len(), 2);
    assert_eq!(memory.tensors[output.0].slot, Some(0));
    assert_eq!(memory.tensors[output.0].lifetime.last, 2);
    assert_eq!(memory.temporary_bytes, 24);
}

// verifies: REQ-CAP-008
#[test]
fn capabilities_reject_unsupported_runtime_operations() {
    let mut graph = Graph::new("capabilities");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2, 3]))
        .unwrap();
    let output = graph.exp("output", input).unwrap();
    graph.set_output(output).unwrap();

    assert!(matches!(
        prepare(&graph, &sample_capabilities()),
        Err(g0_ir::BackendError::UnsupportedOperation {
            operation: Operation::Exp,
            ..
        })
    ));
}

// verifies: REQ-CAP-006
#[test]
fn profile_accepts_conv2d_with_and_without_bias_but_not_dilated() {
    let conv = |with_bias: bool, dilation: usize, pads| {
        let mut graph = Graph::new("conv");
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
        let bias = with_bias.then(|| {
            graph
                .constant_f32("bias", TensorType::new(DType::Float32, vec![1]), vec![0.5])
                .unwrap()
        });
        let output = graph
            .conv2d(
                "output",
                input,
                kernel,
                bias,
                [1, 1],
                pads,
                [dilation, dilation],
                1,
            )
            .unwrap();
        graph.set_output(output).unwrap();
        graph
    };

    let capabilities = sample_capabilities();
    prepare(&conv(false, 1, [0; 4]), &capabilities).unwrap();
    let plan = prepare(&conv(true, 1, [1, 2, 1, 2]), &capabilities).unwrap();
    assert!(plan
        .graph()
        .nodes
        .iter()
        .any(|node| node.operation == Operation::Conv2D));
    assert!(matches!(
        prepare(&conv(true, 2, [0;4]), &capabilities),
        Err(g0_ir::BackendError::ProfileViolation { reason, .. }) if reason.contains("dilations")
    ));
    for pads in [[1, 0, 0, 0], [0, 1, 0, 0]] {
        assert!(matches!(prepare(&conv(true, 1, pads), &capabilities),
            Err(g0_ir::BackendError::ProfileViolation {reason,..}) if reason.contains("symmetric")));
    }
    let strict = capabilities.with_limits(
        Operation::Conv2D,
        g0_ir::OperationLimits::new().with_rule(g0_ir::ProfileRule::BiasRequired),
    );
    prepare(&conv(true, 1, [0; 4]), &strict).unwrap();
    assert!(
        matches!(prepare(&conv(false, 1, [0;4]), &strict), Err(g0_ir::BackendError::ProfileViolation { reason,.. }) if reason.contains("bias"))
    );
}

// verifies: REQ-CAP-008
#[test]
fn optimization_can_remove_an_unsupported_constant_operation() {
    let mut graph = Graph::new("constant_fold");
    let input = graph
        .constant_f32(
            "input",
            TensorType::new(DType::Float32, vec![2]),
            vec![1.0, -2.0],
        )
        .unwrap();
    let output = graph.neg("output", input).unwrap();
    graph.set_output(output).unwrap();

    let capabilities = sample_capabilities();
    assert!(!capabilities.supports_operation(&Operation::Neg));
    assert!(matches!(
        g0_ir::prepare_unoptimized(&graph, &capabilities),
        Err(g0_ir::BackendError::UnsupportedOperation {
            operation: Operation::Neg,
            ..
        })
    ));
    let plan = prepare(&graph, &capabilities).unwrap();

    assert_eq!(plan.graph().nodes.len(), 1);
    assert_eq!(plan.graph().nodes[0].operation, Operation::Constant);
    assert_eq!(plan.execution_order(), &[g0_ir::NodeId(0)]);
}

// verifies: REQ-CAP-005
#[test]
fn rejects_quantization_and_external_weights_without_capabilities() {
    let capabilities = sample_capabilities();

    let mut quantized_graph = Graph::new("quantized");
    let quantized_input = quantized_graph
        .input(
            "input",
            TensorType::new(DType::Float32, vec![2]).with_quantization_spec(LinearQuantization {
                storage_dtype: QuantizedStorageDType::Int8,
                scheme: QuantizationScheme::Symmetric,
                granularity: QuantizationGranularity::PerTensor,
                scales: vec![0.5],
                zero_points: None,
            }),
        )
        .unwrap();
    quantized_graph.set_output(quantized_input).unwrap();
    assert!(matches!(
        prepare(&quantized_graph, &capabilities),
        Err(g0_ir::BackendError::UnsupportedQuantization { .. })
    ));

    let mut external_graph = Graph::new("external");
    let external = external_graph
        .constant_external(
            "weights",
            TensorType::new(DType::Float32, vec![2]),
            ExternalTensorData {
                package: "weights.bin".to_string(),
                offset: 0,
                byte_length: 8,
                element_count: 2,
                storage_dtype: WeightStorageDType::Float32,
            },
        )
        .unwrap();
    external_graph.set_output(external).unwrap();
    assert!(capabilities.supports_external_weights);
    prepare(&external_graph, &capabilities).unwrap();
    assert!(matches!(
        prepare(
            &external_graph,
            &capabilities
                .clone()
                .with_external_weights([WeightStorageDType::Float16])
        ),
        Err(g0_ir::BackendError::UnsupportedExternalWeights { .. })
    ));
    prepare(
        &quantized_graph,
        &capabilities.clone().with_quantization(true),
    )
    .unwrap();
    let mut without_external = capabilities;
    without_external.supports_external_weights = false;
    assert!(matches!(
        prepare(&external_graph, &without_external),
        Err(g0_ir::BackendError::UnsupportedExternalWeights { .. })
    ));
}

// clarifies: REQ-CAP-001
#[test]
fn can_accept_a_custom_capability_profile() {
    let mut graph = Graph::new("custom_profile");
    let input = graph
        .input("input", TensorType::new(DType::Float32, vec![2]))
        .unwrap();
    let output = graph.neg("output", input).unwrap();
    graph.set_output(output).unwrap();

    let mut capabilities = sample_capabilities();
    assert!(matches!(
        prepare(&graph, &capabilities),
        Err(g0_ir::BackendError::UnsupportedOperation {
            operation: Operation::Neg,
            ..
        })
    ));

    capabilities.operations.push(Operation::Neg);
    let plan = prepare(&graph, &capabilities).unwrap();
    assert_eq!(plan.graph().nodes.last().unwrap().operation, Operation::Neg);
}

// verifies: REQ-MEM-001
// clarifies: REQ-MEM-002
// clarifies: REQ-MEM-003
// verifies: REQ-MEM-005
// verifies: REQ-MEM-008
#[test]
fn memory_plan_reuses_only_disjoint_lifetimes_and_preserves_outputs() {
    let mut g = Graph::new("memory");
    let ty = TensorType::new(DType::Float32, vec![4]);
    let x = g.input("x", ty.clone()).unwrap();
    let w = g.constant_f32("w", ty, vec![1.; 4]).unwrap();
    let a = g.add("a", x, w).unwrap();
    let b = g.relu("b", a).unwrap();
    let c = g.add("c", a, b).unwrap();
    let d = g.relu("d", c).unwrap();
    let e = g.add("e", d, d).unwrap();
    g.set_output(b).unwrap();
    g.set_output(e).unwrap();
    g.add_state_with_depth(x, e, 3).unwrap();
    let build = || g0_ir::prepare_unoptimized(&g, &g0_ir::backends::rust::capabilities()).unwrap();
    let plan = build();
    let mem = plan.memory_plan();
    assert_eq!(mem, build().memory_plan());
    assert_eq!((mem.constant_bytes, mem.state_bytes), (16, 48));
    assert_eq!(mem.tensors[x.0].slot, None);
    assert_eq!(mem.tensors[w.0].slot, None);
    assert_eq!(mem.temporary_bytes, mem.slots.iter().sum::<usize>());
    assert!(mem.temporary_bytes < 5 * 16);
    assert_eq!(mem.tensors[d.0].lifetime.uses, 2);
    assert_eq!(mem.tensors[b.0].lifetime.last, g.nodes.len());
    for (i, t) in mem.tensors.iter().enumerate() {
        if let Some(slot) = t.slot {
            assert!(mem.slots[slot] >= t.bytes);
            for u in &mem.tensors[..i] {
                if u.slot == t.slot {
                    assert!(
                        u.lifetime.last < t.lifetime.first || t.lifetime.last < u.lifetime.first
                    );
                }
            }
        }
    }
}

// verifies: REQ-MEM-006
#[test]
fn memory_plan_counts_promoted_widths() {
    let caps = Capabilities::new("reference widths")
        .with_opset_versions([1])
        .with_operations([Operation::Input])
        .with_dtypes([DType::Int32, DType::Float16, DType::BFloat16])
        .with_promoted_dtypes([DType::Float16, DType::BFloat16]);
    for (dtype, width) in [(DType::Int32, 8), (DType::Float16, 4), (DType::BFloat16, 4)] {
        let mut g = Graph::new("widths");
        let x = g.input("x", TensorType::new(dtype, vec![5])).unwrap();
        g.set_output(x).unwrap();
        let plan = g0_ir::prepare_unoptimized(&g, &caps).unwrap();
        assert_eq!(plan.memory_plan().tensors[x.0].bytes, 5 * width);
    }
}

// verifies: REQ-MEM-007
#[test]
fn memory_plan_rejects_tensor_size_overflow() {
    let mut g = Graph::new("memory");
    let x = g
        .input("x", TensorType::new(DType::Int32, vec![usize::MAX, 2]))
        .unwrap();
    g.set_output(x).unwrap();
    let caps = g0_ir::backends::rust::capabilities();
    assert!(prepare(&g, &caps)
        .unwrap_err()
        .to_string()
        .contains("overflow"));
}

// verifies: REQ-MEM-002
#[test]
fn memory_plan_selects_the_smallest_sufficient_slot() {
    let mut g = Graph::new("best_fit");
    let x = g
        .input("x", TensorType::new(DType::Float32, vec![28]))
        .unwrap();
    // Keep all three slices live until concat, with the largest allocated first.
    let large = g.slice("large", x, [0], [16], None, None).unwrap();
    let small = g.slice("small", x, [16], [20], None, None).unwrap();
    let medium = g.slice("medium", x, [20], [28], None, None).unwrap();
    let all = g.concat("all", [large, small, medium], 0).unwrap();
    let out = g.slice("out", all, [0], [6], None, None).unwrap();
    g.set_output(out).unwrap();

    let plan = g0_ir::prepare_unoptimized(&g, &g0_ir::backends::rust::capabilities()).unwrap();
    let mem = plan.memory_plan();
    for (id, capacity) in [(large, 64), (small, 16), (medium, 32)] {
        let t = &mem.tensors[id.0];
        assert_eq!(mem.slots[t.slot.unwrap()], capacity);
        assert!(t.lifetime.last < mem.tensors[out.0].lifetime.first);
    }
    assert_eq!(mem.tensors[out.0].bytes, 24);
    assert_eq!(mem.tensors[out.0].slot, mem.tensors[medium.0].slot);
}

// verifies: REQ-MEM-003
#[test]
fn memory_plan_breaks_capacity_ties_by_slot_id() {
    let mut g = Graph::new("tie_break");
    let x = g
        .input("x", TensorType::new(DType::Float32, vec![4]))
        .unwrap();
    let first = g.relu("first", x).unwrap();
    let second = g.neg("second", x).unwrap();
    let doubled = g.concat("doubled", [second, second], 0).unwrap();
    let all = g.concat("all", [first, doubled], 0).unwrap();
    let out = g.slice("out", all, [0], [4], None, None).unwrap();
    g.set_output(out).unwrap();

    let plan = g0_ir::prepare_unoptimized(&g, &g0_ir::backends::rust::capabilities()).unwrap();
    let mem = plan.memory_plan();
    let (a, b, result) = (
        &mem.tensors[first.0],
        &mem.tensors[second.0],
        &mem.tensors[out.0],
    );
    let (low, high) = (a.slot.unwrap(), b.slot.unwrap());
    assert!(low < high);
    assert_eq!(mem.slots[low], mem.slots[high]);
    assert!(b.lifetime.last < a.lifetime.last && a.lifetime.last < result.lifetime.first);
    assert_eq!(result.slot, Some(low));
}

// verifies: REQ-MEM-004
#[test]
fn memory_plan_keeps_equal_sized_different_dtypes_apart() {
    let mut g = Graph::new("dtype_isolation");
    let x = g
        .input("x", TensorType::new(DType::Float32, vec![4]))
        .unwrap();
    let wide = g.cast("wide", x, DType::Float64).unwrap();
    let narrow = g.cast("narrow", wide, DType::Float32).unwrap();
    let out = g.cast("out", narrow, DType::Int64).unwrap();
    g.set_output(out).unwrap();

    let plan = g0_ir::prepare_unoptimized(&g, &g0_ir::backends::rust::capabilities()).unwrap();
    let mem = plan.memory_plan();
    let (a, b) = (&mem.tensors[wide.0], &mem.tensors[out.0]);
    assert_eq!(mem.slots[a.slot.unwrap()], b.bytes);
    assert!(a.lifetime.last < b.lifetime.first);
    assert_ne!(a.slot.unwrap(), b.slot.unwrap());
}

fn assert_budget_overflow(graph: &Graph) {
    let caps = g0_ir::backends::rust::capabilities();
    let error = g0_ir::prepare_unoptimized(graph, &caps).unwrap_err();
    assert!(
        matches!(error, g0_ir::BackendError::Other { backend, message }
        if backend == "memory planner" && message.contains("overflow"))
    );
}

// verifies: REQ-MEM-009
#[test]
fn memory_plan_checks_state_depth_and_sum() {
    // One four-byte tensor times depth overflows. Two half-sized lines
    // each fit in usize and overflow only when added together.
    let depth = usize::MAX / 4 + 1;
    for pairs in [1, 2] {
        let mut g = Graph::new("state_budget");
        for i in 0..pairs {
            let x = g
                .input(format!("x{i}"), TensorType::new(DType::Float32, vec![1]))
                .unwrap();
            g.set_output(x).unwrap();
            g.add_state_with_depth(x, x, depth / pairs).unwrap();
            if pairs == 2 && i == 0 {
                let caps = g0_ir::backends::rust::capabilities();
                let plan = g0_ir::prepare_unoptimized(&g, &caps).unwrap();
                assert_eq!(plan.memory_plan().state_bytes, depth * 2);
            }
        }
        assert_budget_overflow(&g);
    }
}

// verifies: REQ-MEM-009
#[test]
fn memory_plan_checks_constant_and_temporary_sums() {
    // Two payloads fit in usize. A third overflows either budget.
    // External references and graph inputs require no backing allocation.
    let elements = isize::MAX as usize / 4;
    let ty = TensorType::new(DType::Float32, vec![elements]);
    let mut constants = Graph::new("constant_budget");
    let mut temps = Graph::new("temporary_budget");
    let x = temps.input("x", ty.clone()).unwrap();
    let caps = g0_ir::backends::rust::capabilities();
    for i in 0..3 {
        let w = constants
            .constant_external(
                format!("w{i}"),
                ty.clone(),
                ExternalTensorData {
                    package: format!("w{i}.girw"),
                    offset: 0,
                    byte_length: (4 * elements) as u64,
                    element_count: elements,
                    storage_dtype: WeightStorageDType::Float32,
                },
            )
            .unwrap();
        constants.set_output(w).unwrap();
        let y = temps.relu(format!("y{i}"), x).unwrap();
        temps.set_output(y).unwrap();
        if i == 1 {
            for graph in [&constants, &temps] {
                g0_ir::prepare_unoptimized(graph, &caps).unwrap();
            }
        }
    }
    assert_budget_overflow(&constants);
    assert_budget_overflow(&temps);
}

// verifies: REQ-CAP-007
#[test]
fn profile_rules_distinguish_axes_output_rank_and_input_roles() {
    let caps = sample_capabilities().with_limits(
        Operation::Reshape,
        g0_ir::OperationLimits::new().with_rule(g0_ir::ProfileRule::FlattenTo2d),
    );
    let mut graph = Graph::new("limits");
    let x = graph
        .input("x", TensorType::new(DType::Float32, [2, 3]))
        .unwrap();
    let check = |mut graph: Graph, output, violation: Option<&str>| {
        graph.set_output(output).unwrap();
        let result = prepare(&graph, &caps);
        if let Some(expected) = violation {
            assert!(
                matches!(result,Err(g0_ir::BackendError::ProfileViolation {reason,..}) if reason.contains(expected))
            );
        } else {
            result.unwrap();
        }
    };
    for axis in [-1, 1, 0] {
        let mut g = graph.clone();
        let out = g.softmax_with_axis("soft", x, axis).unwrap();
        check(g, out, (axis == 0).then_some("last axis"));
    }
    for shape in [vec![3, 2], vec![6]] {
        let mut g = graph.clone();
        let out = g.reshape("r", x, shape.clone()).unwrap();
        check(g, out, (shape.len() != 2).then_some("batch"));
    }
    for dtype in [
        DType::Float32,
        DType::Float16,
        DType::BFloat16,
        DType::Int64,
    ] {
        let mut g = Graph::new("roles");
        let x = g.input("x", TensorType::new(dtype.clone(), [2])).unwrap();
        let out = g.add("sum", x, x).unwrap();
        check(g, out, (dtype == DType::Int64).then_some("input dtype"));
    }
}
