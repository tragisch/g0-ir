//! Typed If and While regions on the reference executor (runtime version 3).

use g0_ir::{
    DType, Graph, Operation, Region, RegionPort, RegionProgram, RegionSession, RegionStep,
    RegionType, RuntimeTensor, TensorType, TensorValue, ValueId,
};

fn f32s(shape: &[usize]) -> RegionType {
    RegionType::new(DType::Float32, shape.to_vec())
}

fn scalar() -> RegionType {
    f32s(&[])
}

fn port(name: &str, ty: RegionType) -> RegionPort {
    RegionPort::new(name, ty)
}

fn names(list: &[&str]) -> Vec<String> {
    list.iter().map(|name| name.to_string()).collect()
}

fn tensor(shape: &[usize], data: Vec<f32>) -> RuntimeTensor {
    RuntimeTensor {
        dtype: DType::Float32,
        shape: shape.to_vec(),
        value: TensorValue::F32(data),
    }
}

fn graph_step(graph: Graph, inputs: &[&str], outputs: &[&str]) -> RegionStep {
    RegionStep::Graph {
        graph,
        inputs: names(inputs),
        outputs: names(outputs),
    }
}

fn input(graph: &mut Graph, name: &str, shape: &[usize]) -> ValueId {
    graph
        .input(name, TensorType::new(DType::Float32, shape.to_vec()))
        .unwrap()
}

fn constant(graph: &mut Graph, name: &str, value: f32) -> ValueId {
    graph
        .constant_f32(
            name,
            TensorType::new(DType::Float32, Vec::<usize>::new()),
            vec![value],
        )
        .unwrap()
}

/// `s = sum(x)`, `c = s < 0`.
fn decide() -> Graph {
    let mut graph = Graph::new("decide");
    let x = input(&mut graph, "x", &[3]);
    let s = graph.reduce_sum("s", x, vec![0], false).unwrap();
    let zero = constant(&mut graph, "zero", 0.0);
    let c = graph.compare("c", Operation::Less, s, zero).unwrap();
    graph.set_output(s).unwrap();
    graph.set_output(c).unwrap();
    graph
}

/// `y = -x * s`.
fn negate() -> Graph {
    let mut graph = Graph::new("negate");
    let x = input(&mut graph, "x", &[3]);
    let s = input(&mut graph, "s", &[]);
    let product = graph.mul("product", x, s).unwrap();
    let y = graph.neg("y", product).unwrap();
    graph.set_output(y).unwrap();
    graph
}

/// `y = x + x[int(x[0])]`; fails if `x[0]` is not a valid index.
fn shift() -> Graph {
    let mut graph = Graph::new("shift");
    let x = input(&mut graph, "x", &[3]);
    let _s = input(&mut graph, "s", &[]);
    let first = graph
        .slice("first", x, vec![0], vec![1], Some(vec![0]), None)
        .unwrap();
    let index = graph.cast("index", first, DType::Int64).unwrap();
    let picked = graph.gather("picked", x, index, 0).unwrap();
    let y = graph.add("y", x, picked).unwrap();
    graph.set_output(y).unwrap();
    graph
}

fn branch(graph: Graph) -> Region {
    Region {
        inputs: vec![port("x", f32s(&[3])), port("s", scalar())],
        steps: vec![graph_step(graph, &["x", "s"], &["y"])],
        outputs: names(&["y"]),
    }
}

fn conditional(then_region: Region, else_region: Region) -> Region {
    Region {
        inputs: vec![port("x", f32s(&[3]))],
        steps: vec![
            graph_step(decide(), &["x"], &["s", "c"]),
            RegionStep::If {
                condition: "c".into(),
                inputs: names(&["x", "s"]),
                then_region,
                else_region,
                outputs: names(&["y"]),
            },
        ],
        outputs: names(&["y", "s"]),
    }
}

fn values(tensor: &RuntimeTensor) -> &[f32] {
    tensor.value.as_f32().unwrap()
}

// verifies: REQ-DYN-008
#[test]
fn if_runs_only_the_branch_selected_by_a_computed_condition() {
    let program = RegionProgram::new("if", conditional(branch(negate()), branch(shift()))).unwrap();
    let session = RegionSession::new(program.clone()).unwrap();
    // The else branch would fail on this input: index -100.
    let negative = [-100.0f32, 1.0, 2.0];
    let shifted = g0_ir::ReferenceExecutor::new(shift()).unwrap();
    assert!(shifted
        .execute_typed_outputs_positional(&[
            TensorValue::F32(negative.to_vec()),
            TensorValue::F32(vec![0.0])
        ])
        .is_err());
    for x in [negative, [1.0, 2.0, 3.0], [2.0, -1.0, 0.5], [0.0, 0.0, 0.0]] {
        let inputs = [tensor(&[3], x.to_vec())];
        let (outputs, counts) = session.execute_counted(&inputs, 0).unwrap();
        // Independent calculation.
        let s: f32 = x.iter().sum();
        let expected: Vec<f32> = if s < 0.0 {
            x.iter().map(|v| -(v * s)).collect()
        } else {
            let picked = x[x[0] as usize];
            x.iter().map(|v| v + picked).collect()
        };
        assert_eq!(values(&outputs[0]), expected, "x = {x:?}");
        assert_eq!(values(&outputs[1]), [s]);
        assert_eq!(counts.graph_runs, 2, "one decision and one branch");
        assert_eq!(inputs[0], tensor(&[3], x.to_vec()));
    }
    // The selected branch's failure reaches the caller; the session stays usable.
    let error = session
        .execute(&[tensor(&[3], vec![7.0, 0.0, 0.0])], 0)
        .unwrap_err();
    assert!(error.contains("body.steps[1].else.steps[0]"), "{error}");
    assert!(session
        .execute(&[tensor(&[3], vec![1.0, 2.0, 3.0])], 0)
        .is_ok());
    // Byte-stable round trip.
    let wire = program.to_json();
    let read = RegionProgram::from_json(&wire).unwrap();
    assert_eq!(read, program);
    assert_eq!(read.to_json(), wire);
    assert!(matches!(
        g0_ir::serialization::json::from_json(&wire),
        Err(g0_ir::serialization::json::JsonError::RuntimeModel)
    ));
}

fn rejected(region: Region, needle: &str) {
    let error = RegionProgram::new("bad", region).unwrap_err();
    assert!(error.contains(needle), "{error} does not mention {needle}");
}

// verifies: REQ-DYN-008
#[test]
fn if_rejects_mismatched_signatures_invalid_references_and_captures() {
    // Else returns a different type.
    let mut narrow = Graph::new("narrow");
    let x = input(&mut narrow, "x", &[3]);
    let _s = input(&mut narrow, "s", &[]);
    let y = narrow.reduce_sum("y", x, vec![0], true).unwrap();
    narrow.set_output(y).unwrap();
    rejected(
        conditional(branch(negate()), branch(narrow)),
        "else results",
    );
    // A branch declares other inputs than the If passes.
    let mut wrong = branch(negate());
    wrong.inputs[1] = port("s", f32s(&[1]));
    rejected(conditional(branch(negate()), wrong), "branch inputs");
    // An undefined name.
    let mut region = conditional(branch(negate()), branch(shift()));
    if let RegionStep::If { inputs, .. } = &mut region.steps[1] {
        inputs[1] = "missing".into();
    }
    rejected(region, "`missing` is not defined");
    // An implicit capture: the branch reads `s` without declaring it.
    let capture = Region {
        inputs: vec![port("x", f32s(&[3])), port("t", scalar())],
        steps: vec![graph_step(negate(), &["x", "s"], &["y"])],
        outputs: names(&["y"]),
    };
    let mut renamed = branch(negate());
    renamed.inputs[1] = port("t", scalar());
    renamed.steps = vec![graph_step(negate(), &["x", "t"], &["y"])];
    rejected(
        conditional(capture, renamed),
        "body.steps[1].then.steps[0]: `s` is not defined",
    );
    // A condition that is not a scalar bool.
    let mut region = conditional(branch(negate()), branch(shift()));
    if let RegionStep::If { condition, .. } = &mut region.steps[1] {
        *condition = "s".into();
    }
    rejected(region, "condition type");
    // A name defined twice.
    let mut region = conditional(branch(negate()), branch(shift()));
    if let RegionStep::If { outputs, .. } = &mut region.steps[1] {
        outputs[0] = "s".into();
    }
    rejected(region, "`s` is defined twice");
    // Unknown fields and versions are rejected by the reader.
    let program = RegionProgram::new("if", conditional(branch(negate()), branch(shift()))).unwrap();
    let wire = program.to_json();
    for bad in [
        wire.replacen("\"runtime_version\":3", "\"runtime_version\":4", 1),
        wire.replacen("\"kind\":\"if\"", "\"kind\":\"switch\"", 1),
        wire.replacen(
            "\"outputs\":[\"y\",\"s\"]",
            "\"outputs\":[\"y\",\"s\"],\"extra\":1",
            1,
        ),
    ] {
        assert!(RegionProgram::from_json(&bad).is_err(), "{bad}");
    }
}

/// Carry `(i, n, acc)`: `i < n`.
fn below() -> Region {
    let mut graph = Graph::new("below");
    let i = input(&mut graph, "i", &[]);
    let n = input(&mut graph, "n", &[]);
    let _acc = input(&mut graph, "acc", &[2]);
    let c = graph.compare("c", Operation::Less, i, n).unwrap();
    graph.set_output(c).unwrap();
    Region {
        inputs: carry_ports(),
        steps: vec![graph_step(graph, &["i", "n", "acc"], &["c"])],
        outputs: names(&["c"]),
    }
}

fn carry_ports() -> Vec<RegionPort> {
    vec![
        port("i", scalar()),
        port("n", scalar()),
        port("acc", f32s(&[2])),
    ]
}

/// `i + 1`, `n`, `acc * scale + offset`.
fn step(scale: f32, offset: f32) -> Graph {
    let mut graph = Graph::new("step");
    let i = input(&mut graph, "i", &[]);
    let n = input(&mut graph, "n", &[]);
    let acc = input(&mut graph, "acc", &[2]);
    let one = constant(&mut graph, "one", 1.0);
    let scale = constant(&mut graph, "scale", scale);
    let offset = constant(&mut graph, "offset", offset);
    let next = graph.add("next", i, one).unwrap();
    let scaled = graph.mul("scaled", acc, scale).unwrap();
    let acc = graph.add("acc_next", scaled, offset).unwrap();
    let zero = graph_zero(&mut graph);
    let same = graph.add("n_next", n, zero).unwrap();
    graph.set_output(next).unwrap();
    graph.set_output(same).unwrap();
    graph.set_output(acc).unwrap();
    graph
}

fn graph_zero(graph: &mut Graph) -> ValueId {
    constant(graph, "zero", 0.0)
}

fn counting_loop(body: Region) -> Region {
    Region {
        inputs: carry_ports(),
        steps: vec![RegionStep::While {
            inputs: names(&["i", "n", "acc"]),
            condition: below(),
            body,
            outputs: names(&["i_end", "n_end", "acc_end"]),
        }],
        outputs: names(&["i_end", "acc_end"]),
    }
}

fn simple_body() -> Region {
    Region {
        inputs: carry_ports(),
        steps: vec![graph_step(
            step(0.5, 1.0),
            &["i", "n", "acc"],
            &["i2", "n2", "acc2"],
        )],
        outputs: names(&["i2", "n2", "acc2"]),
    }
}

/// While body: an If on `i < 3` whose then branch runs an inner While that
/// doubles `acc` twice (counter `k` from 0 to 2), else adds 1; then `i + 1`.
fn nested_body() -> Region {
    let mut inner_condition = Graph::new("inner_condition");
    let k = input(&mut inner_condition, "k", &[]);
    let _acc = input(&mut inner_condition, "acc", &[2]);
    let two = constant(&mut inner_condition, "two", 2.0);
    let c = inner_condition
        .compare("c", Operation::Less, k, two)
        .unwrap();
    inner_condition.set_output(c).unwrap();
    let mut inner_step = Graph::new("inner_step");
    let k = input(&mut inner_step, "k", &[]);
    let acc = input(&mut inner_step, "acc", &[2]);
    let one = constant(&mut inner_step, "one", 1.0);
    let two = constant(&mut inner_step, "two", 2.0);
    let k2 = inner_step.add("k2", k, one).unwrap();
    let acc2 = inner_step.mul("acc2", acc, two).unwrap();
    inner_step.set_output(k2).unwrap();
    inner_step.set_output(acc2).unwrap();
    let inner_ports = || vec![port("k", scalar()), port("acc", f32s(&[2]))];
    let mut start = Graph::new("start");
    let _acc = input(&mut start, "acc", &[2]);
    let zero = constant(&mut start, "zero", 0.0);
    let k0 = start.relu("k0", zero).unwrap();
    start.set_output(k0).unwrap();
    let then_region = Region {
        inputs: vec![port("acc", f32s(&[2]))],
        steps: vec![
            graph_step(start, &["acc"], &["k0"]),
            RegionStep::While {
                inputs: names(&["k0", "acc"]),
                condition: Region {
                    inputs: inner_ports(),
                    steps: vec![graph_step(inner_condition, &["k", "acc"], &["c"])],
                    outputs: names(&["c"]),
                },
                body: Region {
                    inputs: inner_ports(),
                    steps: vec![graph_step(inner_step, &["k", "acc"], &["k2", "acc2"])],
                    outputs: names(&["k2", "acc2"]),
                },
                outputs: names(&["k_end", "doubled"]),
            },
        ],
        outputs: names(&["doubled"]),
    };
    let mut plus = Graph::new("plus");
    let acc = input(&mut plus, "acc", &[2]);
    let one = constant(&mut plus, "one", 1.0);
    let added = plus.add("added", acc, one).unwrap();
    plus.set_output(added).unwrap();
    let else_region = Region {
        inputs: vec![port("acc", f32s(&[2]))],
        steps: vec![graph_step(plus, &["acc"], &["added"])],
        outputs: names(&["added"]),
    };
    let mut early = Graph::new("early");
    let i = input(&mut early, "i", &[]);
    let three = constant(&mut early, "three", 3.0);
    let c = early.compare("c", Operation::Less, i, three).unwrap();
    early.set_output(c).unwrap();
    Region {
        inputs: carry_ports(),
        steps: vec![
            graph_step(early, &["i"], &["early"]),
            RegionStep::If {
                condition: "early".into(),
                inputs: names(&["acc"]),
                then_region,
                else_region,
                outputs: names(&["acc_mid"]),
            },
            graph_step(
                step(1.0, 0.0),
                &["i", "n", "acc_mid"],
                &["i2", "n2", "acc2"],
            ),
        ],
        outputs: names(&["i2", "n2", "acc2"]),
    }
}

fn carry(n: f32, acc: [f32; 2]) -> [RuntimeTensor; 3] {
    [
        tensor(&[], vec![0.0]),
        tensor(&[], vec![n]),
        tensor(&[2], acc.to_vec()),
    ]
}

// verifies: REQ-DYN-017
#[test]
fn while_loops_carry_typed_values_with_nesting_and_a_budget() {
    let simple = RegionProgram::new("loop", counting_loop(simple_body())).unwrap();
    let nested = RegionProgram::new("nested", counting_loop(nested_body())).unwrap();
    for program in [&simple, &nested] {
        let wire = program.to_json();
        assert_eq!(RegionProgram::from_json(&wire).unwrap().to_json(), wire);
    }
    let simple = RegionSession::new(simple).unwrap();
    let nested = RegionSession::new(nested).unwrap();
    for n in [0usize, 1, 7, 100] {
        let inputs = carry(n as f32, [1.0, -2.0]);
        // Independent loops.
        let mut acc = [1.0f32, -2.0];
        for _ in 0..n {
            acc = acc.map(|v| v * 0.5 + 1.0);
        }
        let (outputs, counts) = simple.execute_counted(&inputs, n).unwrap();
        assert_eq!(values(&outputs[0]), [n as f32]);
        assert_eq!(values(&outputs[1]), acc);
        assert_eq!(counts.iterations, n);
        let mut acc = [1.0f32, -2.0];
        let mut iterations = 0;
        for i in 0..n {
            iterations += 1;
            if i < 3 {
                acc = acc.map(|v| v * 4.0);
                iterations += 2;
            } else {
                acc = acc.map(|v| v + 1.0);
            }
        }
        let (outputs, counts) = nested.execute_counted(&inputs, iterations).unwrap();
        assert_eq!(values(&outputs[0]), [n as f32]);
        assert_eq!(values(&outputs[1]), acc, "n = {n}");
        assert_eq!(counts.iterations, iterations);
        // One iteration fewer than needed exhausts the budget, nested ones included.
        if iterations > 0 {
            let error = nested.execute(&inputs, iterations - 1).unwrap_err();
            assert!(error.contains("budget"), "{error}");
        }
        assert_eq!(inputs, carry(n as f32, [1.0, -2.0]));
    }
    // Changing carry types are rejected.
    let mut body = simple_body();
    body.inputs[2] = port("acc", f32s(&[3]));
    rejected(counting_loop(body), "body inputs");
    let mut condition = below();
    condition.outputs = names(&["missing"]);
    let mut region = counting_loop(simple_body());
    if let RegionStep::While {
        condition: slot, ..
    } = &mut region.steps[0]
    {
        *slot = condition;
    }
    rejected(region, "`missing` is not defined");
}

/// `acc[int(i)]` must be a valid index: the body fails once `i` reaches 2.
fn indexing_body() -> Region {
    let mut graph = Graph::new("indexing");
    let i = input(&mut graph, "i", &[]);
    let n = input(&mut graph, "n", &[]);
    let acc = input(&mut graph, "acc", &[2]);
    let index = graph.cast("index", i, DType::Int64).unwrap();
    let picked = graph.gather("picked", acc, index, 0).unwrap();
    let one = constant(&mut graph, "one", 1.0);
    let next = graph.add("next", i, one).unwrap();
    let acc2 = graph.add("acc2", acc, picked).unwrap();
    let zero = graph_zero(&mut graph);
    let same = graph.add("n2", n, zero).unwrap();
    graph.set_output(next).unwrap();
    graph.set_output(same).unwrap();
    graph.set_output(acc2).unwrap();
    Region {
        inputs: carry_ports(),
        steps: vec![graph_step(graph, &["i", "n", "acc"], &["i2", "n2", "acc2"])],
        outputs: names(&["i2", "n2", "acc2"]),
    }
}

// verifies: REQ-DYN-017
#[test]
fn a_failed_iteration_leaves_the_carry_and_session_unchanged() {
    let session =
        RegionSession::new(RegionProgram::new("fails", counting_loop(indexing_body())).unwrap())
            .unwrap();
    let failing = carry(3.0, [1.0, 2.0]);
    let error = session.execute(&failing, 10).unwrap_err();
    assert!(error.contains("body.steps[0].body.steps[0]"), "{error}");
    assert_eq!(failing, carry(3.0, [1.0, 2.0]));
    let valid = carry(2.0, [1.0, 2.0]);
    let first = session.execute(&valid, 10).unwrap();
    // acc + acc[0] = [2, 3], then + acc[1] = [5, 6].
    assert_eq!(values(&first[1]), [5.0, 6.0]);
    assert_eq!(session.execute(&failing, 10).unwrap_err(), error);
    assert_eq!(session.execute(&valid, 10).unwrap(), first);
    // Wrong invocation inputs fail before any graph runs.
    assert!(session.execute(&valid[..2], 10).is_err());
    assert!(session
        .execute(
            &[
                valid[0].clone(),
                valid[1].clone(),
                tensor(&[3], vec![0.0; 3])
            ],
            10
        )
        .is_err());
}

// verifies: REQ-DYN-008
#[test]
fn the_cli_checks_and_runs_region_programs() {
    let wire = RegionProgram::new("if", conditional(branch(negate()), branch(shift())))
        .unwrap()
        .to_json();
    let run = |args: &[&str]| {
        let args: Vec<String> = args.iter().map(|arg| arg.to_string()).collect();
        g0_ir::cli::run_args(&args, &[], |_| Ok(wire.clone()))
    };
    assert_eq!(run(&["check", "p.json"]).unwrap(), "ok\n");
    assert_eq!(run(&["json", "p.json"]).unwrap(), wire);
    let output = run(&["run", "p.json", "--input", "x=-100,1,2"]).unwrap();
    assert_eq!(
        output,
        "y (float32 [3]): [-9700, 97, 194]\ns (float32 []): [-97]\n"
    );
    assert!(run(&["run", "p.json"])
        .unwrap_err()
        .contains("missing --input"));
    assert!(run(&["check", "p.json", "--shape", "x=3"]).is_err());
    // No backend advertises runtime version 3.
    let error = run(&["rust", "p.json"]).unwrap_err();
    assert!(error.contains("runtime model"), "{error}");
    let echo =
        g0_ir::plugin::serve_with(
            &g0_ir::backends::rust::RustBackend,
            &[],
            || Ok(wire.clone()),
        );
    assert!(echo.unwrap_err().contains("runtime_version 3"));
}
