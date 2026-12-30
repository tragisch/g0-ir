# Rust API

Add G0-IR as a dependency to a Rust project. During development, use a
path dependency pointing at the checkout's `crates/g0-ir` directory.
For example, from a new Cargo project use this dependency in `Cargo.toml`:

```toml
[dependencies]
g0-ir = { path = "/path/to/G0-IR/crates/g0-ir" }
```

For the published release use `g0-ir = "0.5.0"` (see [release status](../../README.md#release-status)).
Use the source checkout for 0.9.0 runtime shapes, Scan and region programs. Copy the following into
`src/main.rs` and run `cargo run`.

```rust
use g0_ir::{DType, Graph, ReferenceExecutor, TensorType};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let mut graph = Graph::new("linear");
    let x = graph.input("x", TensorType::new(DType::Float32, vec![1, 2]))?;
    let w = graph.constant_f32(
        "w",
        TensorType::new(DType::Float32, vec![2, 2]),
        vec![0.5, -0.25, 1.0, 0.5],
    )?;
    let y = graph.matmul("y", x, w)?;
    let y = graph.relu("y_relu", y)?;
    graph.set_output(y)?;
    graph.validate()?;

    let executor = ReferenceExecutor::new(graph)?;
    let out = executor.execute(&[("x", &[1.0, 2.0])])?;
    println!("{out:?}"); // [2.5, 0.75]
    Ok(())
}
```

Additional entry points:

- Multi-output execution: `executor.execute_outputs(...)` / `executor.execute_typed_outputs(...)`
- Typed inputs: `executor.execute_typed(&[("x", TensorValue::F32(vec![1.0, 2.0]))])`
- External weights (`.girw`): `WeightPackageBuilder`, `FileWeightResolver`, `ReferenceExecutor::new_with_resolver(...)`, `backends::rust::emit_with_resolver(...)`
- Generic backend preparation: `backends::prepare(&graph, &capabilities)` returns a validated, optimized `ExecutionPlan`
- Templates: `serialization::json::from_json_with_dimensions(text, &bindings)` and `declared_dimensions(text)`; `RuntimeGraph::from_template(text)` (or `serialization::json::template_to_runtime(text)` for the envelope) loads a template for a `RuntimeSession`
- Recurrent state: `graph.add_state(input, output)` (or `add_state_with_depth(input, output, k)` for a delay of `k` steps), `executor.initial_state()`, `executor.execute_step(&mut state, &inputs)`

See the [crate guide](../../crates/g0-ir/README.md) and [examples](../../crates/g0-ir/examples).
