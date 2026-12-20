//! Explicit recurrent state: `graph.state` pairs, their JSON form and
//! validation, the executor's step API, and `step_<name>` in generated Rust,
//! for pairs of depth 1 and for delay lines of depth `k > 1`.

mod support;

use std::fs;
use std::process::Command;

use g0_ir::backends::rust;
use g0_ir::serialization::json;
use g0_ir::{
    optimize, DType, ExecutorError, Graph, ReferenceExecutor, StatePair, TensorType, TensorValue,
    ValidationError,
};

fn f32_tensor(shape: &[usize]) -> TensorType {
    TensorType::new(DType::Float32, shape.to_vec())
}

/// `h_next = tanh(x * w + h)`, `y = 2 * h_next`; outputs `[y, h_next]`, with
/// `h_next` fed back as `h`.
fn cell() -> Graph {
    cell_with_depth(1)
}

/// [`cell`] with `h` of step `t` read from `h_next` of step `t - depth`.
fn cell_with_depth(depth: usize) -> Graph {
    let mut graph = Graph::new("cell");
    let x = graph.input("x", f32_tensor(&[1, 2])).unwrap();
    let h = graph.input("h", f32_tensor(&[1, 2])).unwrap();
    let w = graph
        .constant_f32("w", f32_tensor(&[1, 2]), vec![0.5, -1.5])
        .unwrap();
    let two = graph
        .constant_f32("two", f32_tensor(&[1, 2]), vec![2.0, 2.0])
        .unwrap();
    let xw = graph.mul("xw", x, w).unwrap();
    let sum = graph.add("sum", xw, h).unwrap();
    let h_next = graph.tanh("h_next", sum).unwrap();
    let y = graph.mul("y", h_next, two).unwrap();
    graph.set_output(y).unwrap();
    graph.set_output(h_next).unwrap();
    assert_eq!(graph.add_state_with_depth(h, h_next, depth).unwrap(), 0);
    graph
}

/// The same recurrence computed directly in `f32`.
fn expected_steps(inputs: &[[f32; 2]]) -> (Vec<[f32; 2]>, [f32; 2]) {
    let w = [0.5f32, -1.5];
    let mut h = [0.0f32; 2];
    let mut ys = Vec::new();
    for x in inputs {
        for index in 0..2 {
            h[index] = (x[index] * w[index] + h[index]).tanh();
        }
        ys.push([h[0] * 2.0, h[1] * 2.0]);
    }
    (ys, h)
}

const STEPS: [[f32; 2]; 3] = [[1.0, -1.0], [0.25, 2.0], [-3.0, 0.5]];

// clarifies: REQ-STA-004
#[test]
fn builder_records_positions_and_step_signature() {
    let graph = cell();
    assert_eq!(graph.state, vec![StatePair::new(1, 1)]);
    assert_eq!(graph.step_inputs(), vec![0]);
    assert_eq!(graph.step_outputs(), vec![0]);
    graph.validate().unwrap();
}

// clarifies: REQ-STA-002
#[test]
fn executor_steps_feed_state_back() {
    for graph in [cell(), optimize(&cell()).unwrap()] {
        let executor = ReferenceExecutor::new(graph).unwrap();
        let mut state = executor.initial_state().unwrap();
        assert_eq!(state.values(), &[TensorValue::F32(vec![0.0, 0.0])]);
        let (expected, final_state) = expected_steps(&STEPS);
        for (x, y) in STEPS.iter().zip(&expected) {
            let outputs = executor
                .execute_step(&mut state, &[TensorValue::F32(x.to_vec())])
                .unwrap();
            assert_eq!(outputs, vec![TensorValue::F32(y.to_vec())]);
        }
        assert_eq!(state.values(), &[TensorValue::F32(final_state.to_vec())]);
    }
}

// verifies: REQ-STA-005
#[test]
fn step_errors_leave_state_unchanged() {
    let executor = ReferenceExecutor::new(cell()).unwrap();
    let mut state = executor.initial_state().unwrap();
    state.set(0, TensorValue::F32(vec![0.5, 0.5]));
    let before = state.clone();
    assert!(matches!(
        executor.execute_step(&mut state, &[]),
        Err(ExecutorError::InputCountMismatch {
            expected: 1,
            actual: 0
        })
    ));
    assert!(matches!(
        executor.execute_step(&mut state, &[TensorValue::F32(vec![1.0])]),
        Err(ExecutorError::InputLengthMismatch { .. })
    ));
    assert_eq!(state, before);
    // The whole graph still runs as a plain function of all inputs.
    let outputs = executor
        .execute_typed_outputs_positional(&[
            TensorValue::F32(vec![0.0, 0.0]),
            TensorValue::F32(vec![0.0, 0.0]),
        ])
        .unwrap();
    assert_eq!(outputs.len(), 2);
}

// verifies: REQ-STA-006
#[test]
fn json_round_trips_state_and_omits_it_when_empty() {
    let graph = cell();
    let written = json::to_json(&graph);
    assert!(
        written.contains(r#""state":[{"input":1,"output":1}]"#),
        "{written}"
    );
    assert_eq!(json::from_json(&written).unwrap(), graph);

    let mut stateless = cell();
    stateless.state.clear();
    assert!(!json::to_json(&stateless).contains("\"state\""));

    let out_of_range = written.replace(r#""output":1}"#, r#""output":2}"#);
    assert!(json::from_json(&out_of_range).is_err());
}

// verifies: REQ-STA-004
#[test]
fn validation_rejects_malformed_pairs() {
    let reason = |graph: &Graph| match graph.validate() {
        Err(ValidationError::InvalidState { reason, .. }) => reason,
        other => panic!("expected InvalidState, got {other:?}"),
    };

    let mut twice = cell();
    twice.state.push(StatePair::new(1, 0));
    assert!(reason(&twice).contains("already a state input"));

    let mut outputs_twice = cell();
    outputs_twice.state.push(StatePair::new(0, 1));
    assert!(reason(&outputs_twice).contains("already a state output"));

    let mut bad_input = cell();
    bad_input.state[0].input = bad_input.inputs.len();
    assert!(reason(&bad_input).contains("outside the graph inputs"));

    let mut bad_output = cell();
    bad_output.state[0].output = bad_output.outputs.len();
    assert!(reason(&bad_output).contains("outside the graph outputs"));

    for state_type in [f32_tensor(&[3]), TensorType::new(DType::Int32, vec![2])] {
        let mut graph = Graph::new("mismatch");
        let x = graph.input("x", f32_tensor(&[2])).unwrap();
        let s = graph.input("s", state_type).unwrap();
        let y = graph.neg("y", x).unwrap();
        graph.set_output(y).unwrap();
        graph.set_output(s).unwrap();
        graph.validate().unwrap();
        graph.add_state(s, y).unwrap();
        assert!(reason(&graph).contains("differ in dtype or shape"));
    }
}

// clarifies: REQ-RUST-009
#[test]
fn generated_rust_has_state_struct_and_step_function() {
    let code = rust::emit(&cell()).unwrap();
    assert!(code.contains("pub struct CellState"), "{code}");
    assert!(code.contains("pub fn step_cell("), "{code}");
    let directory = std::env::temp_dir().join(format!("g0_ir_state_step_{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("generated.rs");
    let binary = directory.join("generated");
    let calls = STEPS
        .iter()
        .map(|x| {
            format!(
                "    println!(\"{{:?}}\", step_cell(&mut state, &[{:?}f32, {:?}f32]));\n",
                x[0], x[1]
            )
        })
        .collect::<String>();
    fs::write(
        &source,
        format!(
            "{code}\nfn main() {{\n    let mut state = CellState::default();\n{calls}    println!(\"{{:?}}\", state.h);\n}}\n"
        ),
    )
    .unwrap();
    let compile = support::rustc()
        .args([
            source.as_os_str(),
            "--edition=2021".as_ref(),
            "-o".as_ref(),
            binary.as_os_str(),
        ])
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "generated Rust did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&binary).output().unwrap();
    assert!(run.status.success());
    let printed = String::from_utf8(run.stdout).unwrap();
    let (expected, final_state) = expected_steps(&STEPS);
    let mut lines = expected
        .iter()
        .map(|y| format!("{:?}", y.to_vec()))
        .collect::<Vec<_>>();
    lines.push(format!("{:?}", final_state.to_vec()));
    assert_eq!(printed.lines().collect::<Vec<_>>(), lines);
    fs::remove_dir_all(&directory).ok();
}

/// An `int64` counter whose only output is its state: `step_counter` returns `()`.
// clarifies: REQ-RUST-009
#[test]
fn state_only_graph_steps_and_compiles() {
    let mut graph = Graph::new("counter");
    let count = graph
        .input("count", TensorType::new(DType::Int64, vec![1]))
        .unwrap();
    let one = graph
        .constant_i64("one", TensorType::new(DType::Int64, vec![1]), vec![1])
        .unwrap();
    let next = graph.add("next", count, one).unwrap();
    graph.set_output(next).unwrap();
    graph.add_state(count, next).unwrap();

    let executor = ReferenceExecutor::new(graph.clone()).unwrap();
    let mut state = executor.initial_state().unwrap();
    for _ in 0..3 {
        assert!(executor.execute_step(&mut state, &[]).unwrap().is_empty());
    }
    assert_eq!(state.values(), &[TensorValue::I64(vec![3])]);

    let code = rust::emit(&graph).unwrap();
    assert!(
        code.contains("pub fn step_counter(\n    state: &mut CounterState,\n) {"),
        "{code}"
    );
    let directory =
        std::env::temp_dir().join(format!("g0_ir_state_counter_{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("generated.rs");
    let binary = directory.join("generated");
    fs::write(
        &source,
        format!("{code}\nfn main() {{\n    let mut state = CounterState::default();\n    for _ in 0..3 {{ step_counter(&mut state); }}\n    println!(\"{{:?}}\", state.count);\n}}\n"),
    )
    .unwrap();
    let compile = support::rustc()
        .args([
            source.as_os_str(),
            "--edition=2021".as_ref(),
            "-o".as_ref(),
            binary.as_os_str(),
        ])
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "{}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&binary).output().unwrap();
    assert_eq!(String::from_utf8(run.stdout).unwrap(), "[3]\n");
    fs::remove_dir_all(&directory).ok();
}

/// The recurrence of [`cell_with_depth`] computed directly in `f32`: the
/// outputs `y` and the last `depth` values of `h_next`, oldest first.
fn expected_delayed_steps(inputs: &[[f32; 2]], depth: usize) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let w = [0.5f32, -1.5];
    let mut history = vec![[0.0f32; 2]; depth];
    let mut ys = Vec::new();
    for x in inputs {
        let delayed = history[history.len() - depth];
        let mut h = [0.0f32; 2];
        for index in 0..2 {
            h[index] = (x[index] * w[index] + delayed[index]).tanh();
        }
        ys.push([h[0] * 2.0, h[1] * 2.0]);
        history.push(h);
    }
    (ys, history[history.len() - depth..].to_vec())
}

const LONG_STEPS: [[f32; 2]; 6] = [
    [1.0, -1.0],
    [0.25, 2.0],
    [-3.0, 0.5],
    [0.75, 0.0],
    [-0.5, -2.5],
    [2.0, 1.25],
];

// verifies: REQ-STA-001
#[test]
fn builder_records_depth_and_rejects_zero() {
    let graph = cell_with_depth(3);
    assert_eq!(graph.state, vec![StatePair::new(1, 1).with_depth(3)]);
    assert_eq!(graph.state[0].depth, 3);
    assert_eq!(cell().state[0].depth, 1);
    graph.validate().unwrap();

    let mut zero = Graph::new("zero");
    let s = zero.input("s", f32_tensor(&[1])).unwrap();
    let next = zero.neg("next", s).unwrap();
    zero.set_output(next).unwrap();
    assert!(matches!(
        zero.add_state_with_depth(s, next, 0),
        Err(g0_ir::GraphError::Validation(
            ValidationError::InvalidState { pair: 0, .. }
        ))
    ));
    assert!(zero.state.is_empty());
}

// verifies: REQ-STA-002
// verifies: REQ-OPT-002
#[test]
fn executor_delays_state_by_depth_steps() {
    for depth in [1, 2, 3] {
        for graph in [
            cell_with_depth(depth),
            optimize(&cell_with_depth(depth)).unwrap(),
        ] {
            assert_eq!(graph.state[0].depth, depth, "the optimizer keeps the depth");
            let executor = ReferenceExecutor::new(graph).unwrap();
            let mut state = executor.initial_state().unwrap();
            assert_eq!(state.pending(0).unwrap().len(), depth - 1);
            let (expected, history) = expected_delayed_steps(&LONG_STEPS, depth);
            for (x, y) in LONG_STEPS.iter().zip(&expected) {
                let outputs = executor
                    .execute_step(&mut state, &[TensorValue::F32(x.to_vec())])
                    .unwrap();
                assert_eq!(outputs, vec![TensorValue::F32(y.to_vec())], "depth {depth}");
            }
            // The next step reads the oldest of the last `depth` outputs.
            let held = std::iter::once(&state.values()[0])
                .chain(state.pending(0).unwrap())
                .cloned()
                .collect::<Vec<_>>();
            let history = history
                .iter()
                .map(|h| TensorValue::F32(h.to_vec()))
                .collect::<Vec<_>>();
            assert_eq!(held, history, "depth {depth}");
        }
    }
    let executor = ReferenceExecutor::new(cell_with_depth(2)).unwrap();
    assert!(executor.initial_state().unwrap().pending(1).is_none());
}

// verifies: REQ-STA-005
#[test]
fn a_state_of_another_depth_is_rejected() {
    let shallow = ReferenceExecutor::new(cell()).unwrap();
    let deep = ReferenceExecutor::new(cell_with_depth(2)).unwrap();
    let mut state = shallow.initial_state().unwrap();
    let before = state.clone();
    assert_eq!(
        deep.execute_step(&mut state, &[TensorValue::F32(vec![1.0, 1.0])]),
        Err(ExecutorError::StateMismatch {
            expected: 2,
            actual: 1
        })
    );
    assert_eq!(state, before);
}

// verifies: REQ-STA-006
#[test]
fn json_writes_depth_only_above_one_and_rejects_zero() {
    let graph = cell_with_depth(3);
    let written = json::to_json(&graph);
    assert!(
        written.contains(r#""state":[{"input":1,"output":1,"depth":3}]"#),
        "{written}"
    );
    assert_eq!(json::from_json(&written).unwrap(), graph);

    let explicit_one = written.replace(r#""depth":3"#, r#""depth":1"#);
    let read = json::from_json(&explicit_one).unwrap();
    assert_eq!(read, cell());
    assert!(!json::to_json(&read).contains("depth"));

    for bad in [
        r#""depth":0"#,
        r#""depth":-1"#,
        r#""depth":1.5"#,
        r#""depth":"2""#,
    ] {
        let text = written.replace(r#""depth":3"#, bad);
        assert!(
            matches!(json::from_json(&text), Err(g0_ir::JsonError::Schema(_))),
            "{bad}"
        );
    }
}

// verifies: REQ-STA-001
#[test]
fn validation_rejects_depth_zero() {
    let mut graph = cell();
    graph.state[0] = graph.state[0].with_depth(0);
    match graph.validate() {
        Err(ValidationError::InvalidState { pair: 0, reason }) => {
            assert!(reason.contains("depth"), "{reason}")
        }
        other => panic!("expected InvalidState, got {other:?}"),
    }
}

/// Compiles `code` with `main_body` as `fn main` and returns its stdout.
fn compile_and_run(tag: &str, code: &str, main_body: &str) -> String {
    let directory = std::env::temp_dir().join(format!("g0_ir_state_{tag}_{}", std::process::id()));
    fs::create_dir_all(&directory).unwrap();
    let source = directory.join("generated.rs");
    let binary = directory.join("generated");
    fs::write(&source, format!("{code}\nfn main() {{\n{main_body}}}\n")).unwrap();
    let compile = support::rustc()
        .args([
            source.as_os_str(),
            "--edition=2021".as_ref(),
            "-o".as_ref(),
            binary.as_os_str(),
        ])
        .output()
        .unwrap();
    assert!(
        compile.status.success(),
        "generated Rust did not compile: {}",
        String::from_utf8_lossy(&compile.stderr)
    );
    let run = Command::new(&binary).output().unwrap();
    assert!(run.status.success());
    fs::remove_dir_all(&directory).ok();
    String::from_utf8(run.stdout).unwrap()
}

/// The generated `step_cell` keeps a ring buffer for depth 3 and agrees bit
/// for bit with the executor, output by output and in the final state.
// verifies: REQ-STA-003
// verifies: REQ-RUST-009
#[test]
fn generated_rust_delay_line_matches_the_executor_bitwise() {
    let depth = 3;
    let graph = cell_with_depth(depth);
    let code = rust::emit(&graph).unwrap();
    let unoptimized = rust::emit_unoptimized(&graph).unwrap();
    assert!(code.contains("pub h_delay: Vec<Vec<f32>>,"), "{code}");
    assert!(code.contains("pub h_delay_next: usize,"), "{code}");
    assert!(
        code.contains("h_delay: vec![vec![0.0f32; 2]; 2],"),
        "{code}"
    );
    assert!(!rust::emit(&cell()).unwrap().contains("_delay"));

    let executor = ReferenceExecutor::new(graph).unwrap();
    let mut state = executor.initial_state().unwrap();
    let bits = |values: &[f32]| values.iter().map(|v| v.to_bits()).collect::<Vec<_>>();
    let mut lines = Vec::new();
    for x in LONG_STEPS {
        let outputs = executor
            .execute_step(&mut state, &[TensorValue::F32(x.to_vec())])
            .unwrap();
        let TensorValue::F32(y) = &outputs[0] else {
            panic!("float32 output")
        };
        lines.push(format!("{:?}", bits(y)));
    }
    let TensorValue::F32(h) = &state.values()[0] else {
        panic!("float32 state")
    };
    lines.push(format!("{:?}", bits(h)));
    for pending in state.pending(0).unwrap() {
        let TensorValue::F32(h) = pending else {
            panic!("float32 state")
        };
        lines.push(format!("{:?}", bits(h)));
    }

    let calls = LONG_STEPS
        .iter()
        .map(|x| {
            format!(
                "    println!(\"{{:?}}\", bits(&step_cell(&mut state, &[{:?}f32, {:?}f32])));\n",
                x[0], x[1]
            )
        })
        .collect::<String>();
    let main_body = format!(
        "    let bits = |v: &[f32]| v.iter().map(|x| x.to_bits()).collect::<Vec<_>>();\n    let mut state = CellState::default();\n{calls}    println!(\"{{:?}}\", bits(&state.h));\n    for offset in 0..{pending} {{\n        println!(\"{{:?}}\", bits(&state.h_delay[(state.h_delay_next + offset) % {pending}]));\n    }}\n",
        pending = depth - 1
    );
    for source in [code, unoptimized] {
        let printed = compile_and_run("delay_line", &source, &main_body);
        assert_eq!(printed.lines().collect::<Vec<_>>(), lines);
    }
}

fn mixed_delays() -> Graph {
    let mut graph = Graph::new("mixed");
    let int = TensorType::new(DType::Int64, [1]);
    let flags = TensorType::new(DType::Bool, [2]);
    let x = graph.input("x", int.clone()).unwrap();
    let b = graph.input("b", flags.clone()).unwrap();
    let a = graph.input("a", int).unwrap();
    let y = graph.input("y", flags).unwrap();
    graph.outputs = vec![y, a, b, x];
    graph.add_state_with_depth(a, x, 3).unwrap();
    graph.add_state_with_depth(b, y, 2).unwrap();
    graph
}

// verifies: REQ-STA-007
// verifies: REQ-STA-008
#[test]
fn mixed_delays_keep_independent_histories_across_retry() {
    let graph = mixed_delays();
    assert_eq!(json::from_json(&json::to_json(&graph)).unwrap(), graph);
    let executor = ReferenceExecutor::new(graph).unwrap();
    let mut state = executor.initial_state().unwrap();
    let int = |x| TensorValue::I64(vec![x]);
    let flags = |x| TensorValue::Bool(vec![x == 1, x >= 4]);
    assert_eq!(state.values(), [int(0), flags(0)]);
    assert_eq!(state.pending(0).unwrap(), [&int(0), &int(0)]);
    assert_eq!(state.pending(1).unwrap(), [&flags(0)]);
    assert_eq!(state.set(2, int(9)), None);

    for step in 1..=6 {
        let inputs = [int(step), flags(step)];
        if step == 4 {
            assert_eq!(state.set(1, int(9)), Some(flags(2)));
            let before = state.clone();
            assert!(executor.execute_step(&mut state, &inputs).is_err());
            assert_eq!(state, before);
            assert_eq!(state.set(1, flags(2)), Some(int(9)));
        }
        let outputs = executor.execute_step(&mut state, &inputs).unwrap();
        assert_eq!(outputs, [int((step - 3).max(0)), flags(step - 2)]);
    }
    assert_eq!(state.values(), [int(4), flags(5)]);
    assert_eq!(state.pending(0).unwrap(), [&int(5), &int(6)]);
    assert_eq!(state.pending(1).unwrap(), [&flags(6)]);
}

// verifies: REQ-STA-009
// verifies: REQ-RUST-002
// verifies: REQ-RUST-009
#[test]
fn mixed_delays_in_generated_rust() {
    let mut graph = mixed_delays();
    graph.values[0].name = Some("state".into());
    let code = rust::emit(&graph).unwrap();
    let output = compile_and_run(
        "mixed",
        &code,
        r#"
        let mut state = MixedState::default();
        for step in 1..=6 {
            let (a,b) = step_mixed(&mut state, &[step], &[step == 1, step >= 4]);
            println!("{} {:?}", a[0], b);
        }
    "#,
    );
    assert_eq!(output, "0 [false, false]\n0 [false, false]\n0 [true, false]\n1 [false, false]\n2 [false, false]\n3 [false, true]\n");
}

// verifies: REQ-MEM-011
#[test]
fn optimized_memory_sums_mixed_delays() {
    let plan = g0_ir::prepare(&mixed_delays(), &rust::capabilities()).unwrap();
    let memory = plan.memory_plan();
    assert_eq!(memory.state_bytes, 3 * 8 + 2 * 2);
    assert_eq!(memory.temporary_bytes, 0);
    assert_eq!(memory.constant_bytes, 0);
}

// verifies: REQ-RUST-002
// verifies: REQ-RUST-009
#[test]
fn delayed_state_fields_do_not_collide_with_user_bindings() {
    let mut graph = Graph::new("collision");
    let tensor = TensorType::new(DType::Float32, [1]);
    let x = graph.input("x", tensor.clone()).unwrap();
    let y = graph.input("x_delay", tensor.clone()).unwrap();
    let z = graph.input("x_delay_next", tensor).unwrap();
    graph.outputs = vec![x, y, z, x];
    graph.add_state_with_depth(x, x, 2).unwrap();
    graph.add_state(y, y).unwrap();
    graph.add_state(z, z).unwrap();
    graph.validate().unwrap();
    for emit in [rust::emit, rust::emit_unoptimized] {
        let code = emit(&graph).unwrap();
        let actual = compile_and_run(
            "collision",
            &code,
            r#"let mut s = CollisionState::default(); s.x[0] = 4.; s.x_delay[0] = 7.; s.x_delay_next[0] = 9.; println!("{:?}", step_collision(&mut s)); println!("{:?}", step_collision(&mut s)); println!("{:?}", step_collision(&mut s));"#,
        );
        assert_eq!(actual, "[4.0]\n[0.0]\n[4.0]\n");
    }
}
