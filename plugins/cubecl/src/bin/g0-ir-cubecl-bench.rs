//! Native host-to-host differential benchmark.
#[cfg(target_os = "macos")]
mod metal {
    use g0_ir::{
        DType, EmitOptions, Graph, ReferenceExecutor, RuntimeTensor, TensorType, TensorValue,
    };
    use g0_ir_cubecl::CubeClSession;
    use std::{path::Path, time::Instant};

    fn ty(shape: &[usize]) -> TensorType {
        TensorType::new(DType::Float32, shape.to_vec())
    }
    fn data(count: usize, seed: usize) -> Vec<f32> {
        (0..count)
            .map(|i| ((i * 13 + seed) % 31) as f32 / 31.0 - 0.5)
            .collect()
    }
    fn tensor(shape: &[usize], value: Vec<f32>) -> RuntimeTensor {
        RuntimeTensor {
            dtype: DType::Float32,
            shape: shape.to_vec(),
            value: TensorValue::F32(value),
        }
    }
    fn load(path: &Path) -> Vec<f32> {
        std::fs::read(path)
            .unwrap()
            .as_chunks::<4>()
            .0
            .iter()
            .map(|v| f32::from_le_bytes(*v))
            .collect()
    }
    fn dense(m: usize, k: usize, n: usize, trained: Option<&Path>) -> (Graph, Vec<RuntimeTensor>) {
        let mut g = Graph::new("dense");
        let x = g.input("x", ty(&[m, k])).unwrap();
        let w = g
            .constant_f32(
                "w",
                ty(&[k, n]),
                trained.map_or_else(|| data(k * n, 3), |p| load(&p.join("w.bin"))),
            )
            .unwrap();
        let b = g
            .constant_f32(
                "b",
                ty(&[n]),
                trained.map_or_else(|| data(n, 5), |p| load(&p.join("b.bin"))),
            )
            .unwrap();
        let mm = g.matmul("mm", x, w).unwrap();
        let a = g.add("add", mm, b).unwrap();
        let y = g.relu("relu", a).unwrap();
        g.set_output(y).unwrap();
        (
            g,
            vec![tensor(
                &[m, k],
                trained.map_or_else(|| data(m * k, 7), |p| load(&p.join("x.bin"))),
            )],
        )
    }
    // links: DES-CUBECL-005
    // satisfies: REQ-CUBECL-009
    pub fn run() {
        let args: Vec<_> = std::env::args().skip(1).collect();
        let case = &args[0];
        let variant = &args[1];
        let round: usize = args[2].parse().unwrap();
        let (graph, inputs) = if case == "mlp" {
            let mut g = Graph::new("mlp");
            let mut x = g.input("x", ty(&[37, 13])).unwrap();
            for (i, (k, n)) in [(13, 17), (17, 7)].into_iter().enumerate() {
                let w = g
                    .constant_f32(format!("w{i}"), ty(&[k, n]), data(k * n, 3 + i))
                    .unwrap();
                let b = g
                    .constant_f32(format!("b{i}"), ty(&[n]), data(n, 5 + i))
                    .unwrap();
                let mm = g.matmul(format!("mm{i}"), x, w).unwrap();
                let a = g.add(format!("add{i}"), mm, b).unwrap();
                x = g.relu(format!("relu{i}"), a).unwrap();
                g.set_output(x).unwrap();
            }
            (g, vec![tensor(&[37, 13], data(37 * 13, 7))])
        } else if case == "attention" {
            let runtime =
                g0_ir::RuntimeGraph::from_json(&std::fs::read_to_string(&args[3]).unwrap())
                    .unwrap();
            let shape = vec![4, 7, 4];
            let graph = runtime.specialize(&[shape.clone(), shape.clone()]).unwrap();
            (
                graph,
                vec![tensor(&shape, data(112, 3)), tensor(&shape, data(112, 7))],
            )
        } else if case == "prepared" {
            let folder = Path::new(&args[3]);
            let graph = g0_ir::serialization::json::from_json(
                &std::fs::read_to_string(folder.join("graph.json")).unwrap(),
            )
            .unwrap();
            let inputs = graph
                .inputs
                .iter()
                .enumerate()
                .map(|(index, id)| {
                    tensor(
                        &graph.values[id.0].tensor.shape,
                        load(&folder.join(format!("input-{index}.f32"))),
                    )
                })
                .collect();
            (graph, inputs)
        } else if let Some(batch) = case.strip_prefix("trained") {
            dense(batch.parse().unwrap(), 512, 256, Some(Path::new(&args[3])))
        } else {
            let dims: Vec<usize> = case.split('x').map(|s| s.parse().unwrap()).collect();
            dense(dims[0], dims[1], dims[2], None)
        };
        let expected = ReferenceExecutor::new(graph.clone())
            .unwrap()
            .execute_typed_outputs_positional(
                &inputs.iter().map(|t| t.value.clone()).collect::<Vec<_>>(),
            )
            .unwrap();
        let fused = variant.starts_with("fused") || variant.starts_with("auto");
        let resident = variant.ends_with("-resident");
        let profiled = resident || variant.ends_with("-profile");
        let variant_name = variant
            .trim_end_matches("-profile")
            .trim_end_matches("-resident");
        let fresh = variant == "fresh1";
        let rows = variant_name
            .chars()
            .last()
            .unwrap()
            .to_digit(10)
            .map(|row| row as usize);
        let options = EmitOptions::new().with_no_optimize(!fused);
        let prepare = || CubeClSession::prepare_with_rows(&graph, &options, 0, rows).unwrap();
        let start = Instant::now();
        let mut session = prepare();
        let setup = start.elapsed().as_nanos();
        for i in 0..111 {
            let start = Instant::now();
            if fresh && i != 0 {
                session = prepare();
            }
            let before = session.stats();
            let (output, timing) = if resident && i > 0 {
                session.execute_resident_profiled().unwrap()
            } else if profiled {
                session.execute_profiled(&inputs).unwrap()
            } else {
                (session.execute(&inputs).unwrap(), Default::default())
            };
            let ns = start.elapsed().as_nanos();
            let after = session.stats();
            let mut max_error = 0f32;
            assert_eq!(output.len(), expected.len());
            for (a, e) in output.iter().zip(&expected) {
                assert_eq!(a.value.as_f32().unwrap().len(), e.as_f32().unwrap().len());
                for (&a, &e) in a.value.as_f32().unwrap().iter().zip(e.as_f32().unwrap()) {
                    assert!(
                        a.is_finite() && (a - e).abs() <= 1e-4 + 1e-4 * e.abs(),
                        "{a} != {e}"
                    );
                    max_error = max_error.max((a - e).abs());
                }
            }
            let intervals = if profiled {
                format!(
                    ",{},{},{},{}",
                    timing.upload_ns, timing.dispatch_ns, timing.sync_ns, timing.read_ns
                )
            } else {
                String::new()
            };
            println!(
                "{case},{variant},{round},{i},{ns},{setup},{max_error},{},{},{},{},{},{},{}{intervals}",
                after.logical_buffers,
                after.logical_bytes,
                after.constant_upload_bytes,
                after.dispatches - before.dispatches,
                after.input_upload_bytes - before.input_upload_bytes,
                after.output_read_bytes - before.output_read_bytes,
                after.output_reads - before.output_reads
            );
        }
    }
}

#[cfg(target_os = "macos")]
fn main() {
    metal::run();
}

#[cfg(not(target_os = "macos"))]
fn main() {
    eprintln!("native Metal requires macOS");
    std::process::exit(1);
}
