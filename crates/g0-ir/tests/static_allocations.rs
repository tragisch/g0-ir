use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;
use std::fmt::Write as _;
use std::path::PathBuf;

use g0_ir::conformance::Corpus;
use g0_ir::{
    prepare, prepare_unoptimized, Capabilities, DType, FileWeightResolver, Graph, Operation,
    ReferenceExecutor, RuntimeTensor, TensorType, TensorValue, WeightStorageDType,
};

#[derive(Clone, Copy, Default)]
struct Measurement {
    calls: usize,
    bytes: usize,
    live: isize,
    peak: isize,
}

thread_local! {
    static MEASUREMENT: Cell<Option<Measurement>> = const { Cell::new(None) };
}

fn record(allocated: Option<usize>, delta: isize) {
    let _ = MEASUREMENT.try_with(|cell| {
        if let Some(mut stats) = cell.get() {
            if let Some(bytes) = allocated {
                stats.calls += 1;
                stats.bytes += bytes;
            }
            stats.live += delta;
            stats.peak = stats.peak.max(stats.live);
            cell.set(Some(stats));
        }
    });
}

struct Counter;

#[global_allocator]
static ALLOCATOR: Counter = Counter;

// SAFETY: all operations forward the original pointer and layout to System.
// The thread-local counter performs no allocation.
unsafe impl GlobalAlloc for Counter {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let ptr = unsafe { System.alloc(layout) };
        if !ptr.is_null() {
            record(Some(layout.size()), layout.size() as isize);
        }
        ptr
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        record(None, -(layout.size() as isize));
        unsafe { System.dealloc(ptr, layout) }
    }

    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, size: usize) -> *mut u8 {
        let ptr = unsafe { System.realloc(ptr, layout, size) };
        if !ptr.is_null() {
            record(Some(size), size as isize - layout.size() as isize);
        }
        ptr
    }
}

fn measure<T>(run: impl FnOnce() -> T) -> (T, Measurement) {
    MEASUREMENT.with(|cell| assert!(cell.replace(Some(Measurement::default())).is_none()));
    let output = run();
    let stats = MEASUREMENT.with(|cell| cell.replace(None).unwrap());
    (output, stats)
}

fn corpus_directory() -> PathBuf {
    let cargo = PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/conformance");
    if cargo.is_dir() {
        cargo
    } else {
        PathBuf::from("crates/g0-ir/tests/fixtures/conformance")
    }
}

// External weight resolution allocates a joined path per read. Use the same
// path length in Cargo, Bazel and the baseline checkout, regardless of their
// absolute locations.
fn staged_weights(corpus: &std::path::Path) -> (PathBuf, PathBuf) {
    let temporary =
        std::env::temp_dir().join(format!("g0-ir-p0-weights-{:010}", std::process::id()));
    let mut weights = temporary.clone();
    let remaining = 512usize.checked_sub(weights.as_os_str().len() + 2).unwrap();
    let first = remaining / 2;
    weights.push("a".repeat(first));
    weights.push("b".repeat(remaining - first));
    assert_eq!(weights.as_os_str().len(), 512);
    std::fs::create_dir_all(&weights).unwrap();
    for file in std::fs::read_dir(corpus).unwrap() {
        let file = file.unwrap();
        if file.path().extension().is_some_and(|ext| ext == "girw") {
            std::fs::copy(file.path(), weights.join(file.file_name())).unwrap();
        }
    }
    (temporary, weights)
}

// verifies: REQ-DYN-003
#[test]
fn warm_static_corpus_allocations_match_p0() {
    let corpus = Corpus::load(corpus_directory()).unwrap();
    let (temporary, weights) = staged_weights(corpus.directory());
    let caps = Capabilities::new("static-baseline")
        .with_opset_versions(1..=5)
        .with_operations(Operation::ALL.iter().cloned())
        .with_dtypes(DType::ALL.iter().cloned())
        .with_external_weights(WeightStorageDType::ALL.iter().cloned())
        .with_quantization(true)
        .with_multiple_outputs(true);
    let mut snapshot = String::new();
    for case in corpus.cases() {
        let inputs = case.named_inputs();
        for (mode, plan) in [
            ("unoptimized", prepare_unoptimized(&case.graph, &caps)),
            ("optimized", prepare(&case.graph, &caps)),
        ] {
            let plan = plan.unwrap();
            let executor = ReferenceExecutor::new_with_resolver(
                plan.graph().clone(),
                FileWeightResolver::new(&weights),
            )
            .unwrap();
            drop(executor.execute_typed_outputs(&inputs).unwrap());
            for _ in 0..3 {
                let (_, stats) = measure(|| drop(executor.execute_typed_outputs(&inputs).unwrap()));
                writeln!(
                    snapshot,
                    "{} {mode} {} {}",
                    case.name, stats.calls, stats.bytes
                )
                .unwrap();
            }
        }
    }
    std::fs::remove_dir_all(temporary).unwrap();
    if let Some(path) = std::env::var_os("G0_IR_CAPTURE_STATIC_ALLOCATIONS") {
        std::fs::write(path, snapshot).unwrap();
        return;
    }
    let baseline = if cfg!(all(target_os = "macos", target_arch = "aarch64")) {
        include_str!("fixtures/static-allocations-macos-arm64.txt")
    } else if cfg!(all(target_os = "linux", target_arch = "x86_64")) {
        include_str!("fixtures/static-allocations-linux-x86_64.txt")
    } else {
        println!("skipping: native P0 allocation baseline is unavailable on this platform");
        return;
    };
    assert_eq!(snapshot.lines().count(), baseline.lines().count());
    for (actual, expected) in snapshot.lines().zip(baseline.lines()) {
        let actual: Vec<_> = actual.split_whitespace().collect();
        let expected: Vec<_> = expected.split_whitespace().collect();
        assert_eq!(&actual[..2], &expected[..2]);
        for i in [2, 3] {
            assert!(
                actual[i].parse::<usize>().unwrap() <= expected[i].parse::<usize>().unwrap(),
                "allocation regression: {actual:?} versus {expected:?}"
            );
        }
    }
}

// verifies: REQ-DYN-009
#[test]
fn scan_peak_memory_excludes_iteration_sized_carry_history() {
    let mut body = Graph::new("scan_memory");
    let carry = body
        .input("carry", TensorType::new(DType::Float32, [8]))
        .unwrap();
    let element = body
        .input("element", TensorType::new(DType::Float32, [8]))
        .unwrap();
    let next = body.add("next", carry, element).unwrap();
    let sample = body.relu("sample", next).unwrap();
    body.set_output(next).unwrap();
    body.set_output(sample).unwrap();
    let wire = format!(
        r#"{{"runtime_version":2,"name":"scan","inputs":["initial","sequence"],"outputs":["final","samples"],"length":null,"body":{}}}"#,
        g0_ir::serialization::json::to_json(&body)
    );
    let session = g0_ir::ScanSession::new(g0_ir::ScanModel::from_json(&wire).unwrap()).unwrap();
    let mut overhead = None;
    for steps in [1, 13, 1000] {
        let inputs = [
            RuntimeTensor {
                dtype: DType::Float32,
                shape: vec![8],
                value: TensorValue::F32(vec![0.; 8]),
            },
            RuntimeTensor {
                dtype: DType::Float32,
                shape: vec![steps, 8],
                value: TensorValue::F32(vec![1.; steps * 8]),
            },
        ];
        drop(session.execute(&inputs, 1000).unwrap());
        let (output, stats) = measure(|| session.execute(&inputs, 1000).unwrap());
        assert_eq!(output[0].value.as_f32().unwrap(), vec![steps as f32; 8]);
        assert_eq!(output[1].shape, [steps, 8]);
        assert_eq!(output[1].value.as_f32().unwrap().len(), steps * 8);
        let sample_bytes = (steps * 8 * std::mem::size_of::<f32>()) as isize;
        let temporary_peak = stats.peak - sample_bytes;
        assert!(temporary_peak >= 0);
        let baseline = *overhead.get_or_insert(temporary_peak);
        assert!(
            temporary_peak <= baseline,
            "retained carry/working bytes grew: {temporary_peak} > {baseline}"
        );
    }
}

// verifies: REQ-DYN-017
#[test]
fn while_peak_memory_is_constant_across_iteration_counts() {
    use g0_ir::{Region, RegionPort, RegionProgram, RegionSession, RegionStep, RegionType};
    let scalar = || RegionType::new(DType::Float32, Vec::<usize>::new());
    let wide = || RegionType::new(DType::Float32, [256]);
    let ports = || {
        vec![
            RegionPort::new("i", scalar()),
            RegionPort::new("n", scalar()),
            RegionPort::new("acc", wide()),
        ]
    };
    let names = |list: &[&str]| list.iter().map(|n| n.to_string()).collect::<Vec<_>>();
    let ty = |shape: &[usize]| TensorType::new(DType::Float32, shape.to_vec());
    let mut condition = Graph::new("condition");
    let i = condition.input("i", ty(&[])).unwrap();
    let n = condition.input("n", ty(&[])).unwrap();
    condition.input("acc", ty(&[256])).unwrap();
    let c = condition.compare("c", Operation::Less, i, n).unwrap();
    condition.set_output(c).unwrap();
    let mut step = Graph::new("step");
    let i = step.input("i", ty(&[])).unwrap();
    let n = step.input("n", ty(&[])).unwrap();
    let acc = step.input("acc", ty(&[256])).unwrap();
    let one = step.constant_f32("one", ty(&[]), vec![1.0]).unwrap();
    let zero = step.constant_f32("zero", ty(&[]), vec![0.0]).unwrap();
    let next = step.add("next", i, one).unwrap();
    let same = step.add("same", n, zero).unwrap();
    let acc2 = step.add("acc2", acc, one).unwrap();
    step.set_output(next).unwrap();
    step.set_output(same).unwrap();
    step.set_output(acc2).unwrap();
    let body = Region {
        inputs: ports(),
        steps: vec![RegionStep::While {
            inputs: names(&["i", "n", "acc"]),
            condition: Region {
                inputs: ports(),
                steps: vec![RegionStep::Graph {
                    graph: condition,
                    inputs: names(&["i", "n", "acc"]),
                    outputs: names(&["c"]),
                }],
                outputs: names(&["c"]),
            },
            body: Region {
                inputs: ports(),
                steps: vec![RegionStep::Graph {
                    graph: step,
                    inputs: names(&["i", "n", "acc"]),
                    outputs: names(&["i2", "n2", "acc2"]),
                }],
                outputs: names(&["i2", "n2", "acc2"]),
            },
            outputs: names(&["i_end", "n_end", "acc_end"]),
        }],
        outputs: names(&["acc_end"]),
    };
    let session = RegionSession::new(RegionProgram::new("memory", body).unwrap()).unwrap();
    let tensor = |shape: Vec<usize>, data: Vec<f32>| RuntimeTensor {
        dtype: DType::Float32,
        shape,
        value: TensorValue::F32(data),
    };
    let mut baseline = None;
    for steps in [1usize, 13, 1000] {
        let inputs = [
            tensor(vec![], vec![0.0]),
            tensor(vec![], vec![steps as f32]),
            tensor(vec![256], vec![0.0; 256]),
        ];
        drop(session.execute(&inputs, steps).unwrap());
        let (output, stats) = measure(|| session.execute(&inputs, steps).unwrap());
        assert_eq!(output[0].value.as_f32().unwrap(), vec![steps as f32; 256]);
        let peak = *baseline.get_or_insert(stats.peak);
        assert!(
            stats.peak <= peak,
            "peak grew with {steps} iterations: {} > {peak}",
            stats.peak
        );
    }
}
