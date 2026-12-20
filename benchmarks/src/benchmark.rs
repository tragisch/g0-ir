// Invoked by benchmarks/run.py, with a temporary directory per workload.
use g0_ir::{
    backends::inline_external_weights, optimize_with_options, serialization::json,
    FileWeightResolver, OptimizationOptions, ReferenceExecutor, TensorValue,
};
use std::{fs, path::Path};
include!("measure.rs");

#[cfg(g0_ir_direct)]
include!(env!("G0_IR_DIRECT_SOURCE"));

fn main() {
    let args: Vec<_> = std::env::args().collect();
    let dir = Path::new(&args[1]);
    let warm = args[2].parse().unwrap();
    let n = args[3].parse().unwrap();
    let batch = args[4].parse().unwrap();
    let text = fs::read_to_string(dir.join("model.json")).unwrap();
    let start = Instant::now();
    let graph = json::from_json(&text).unwrap();
    let parse = start.elapsed().as_nanos();
    let start = Instant::now();
    graph.validate().unwrap();
    let validate = start.elapsed().as_nanos();
    let start = Instant::now();
    let graph =
        inline_external_weights(&graph, &FileWeightResolver::new(dir), "benchmark").unwrap();
    let resolve = start.elapsed().as_nanos();
    let start = Instant::now();
    let optimized = optimize_with_options(&graph, OptimizationOptions::all().with_fusions())
        .unwrap()
        .graph;
    let optimize = start.elapsed().as_nanos();
    let start = Instant::now();
    let source = g0_ir::emitters::rust::emit_rust(&optimized).unwrap();
    let emit = start.elapsed().as_nanos();
    fs::write(dir.join("model.rs"), source).unwrap();
    // The benchmark-only static schedule uses the exact optimized graph.
    if !dir.join("optimized.json").exists() {
        fs::write(dir.join("optimized.json"), json::to_json(&optimized)).unwrap();
    }
    let inputs: Vec<_> = graph
        .inputs
        .iter()
        .enumerate()
        .filter(|(i, _)| !graph.state.iter().any(|pair| pair.input == *i))
        .map(|(i, id)| {
            let dtype = graph.values[id.0].tensor.dtype.as_str();
            g0_ir::conformance::decode(dtype, &fs::read(dir.join(format!("{i}.bin"))).unwrap())
                .unwrap()
        })
        .collect();
    let recurrent = !graph.state.is_empty();
    let start = Instant::now();
    let executor = ReferenceExecutor::new(optimized).unwrap();
    let mut state = executor.initial_state().unwrap();
    let prepare = start.elapsed().as_nanos();
    if !dir.join("order.json").exists() {
        let order: Vec<_> = executor.topological_order().iter().map(|id| id.0).collect();
        fs::write(dir.join("order.json"), format!("{order:?}")).unwrap();
    }
    println!("[{parse},{validate},{resolve},{optimize},{emit},{prepare}]");
    #[cfg(g0_ir_direct)]
    if args.get(5).is_some_and(|mode| mode == "direct") {
        measure_direct(&executor, &inputs, warm, n, batch);
        return;
    }
    measure(
        || {
            let value = if recurrent {
                executor
                    .execute_step(&mut state, &inputs)
                    .unwrap()
                    .remove(0)
            } else {
                executor.execute_typed_positional(&inputs).unwrap()
            };
            match value {
                TensorValue::F32(v) => v,
                TensorValue::Bool(v) => v.into_iter().map(|b| u8::from(b) as f32).collect(),
                _ => unreachable!(),
            }
        },
        warm,
        n,
        batch,
    );
}
