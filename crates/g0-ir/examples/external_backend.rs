//! A backend outside G0-IR: emits a graph as a Mermaid flowchart.
//!
//! The same binary works both ways described in `docs/specifications/plugin-protocol.md`:
//!
//! - as its own CLI with every built-in command plus `mermaid`:
//!   `external_backend mermaid graph.json`
//! - as an external backend of the stock `g0-ir` binary: install or copy it
//!   as `g0-ir-mermaid` on `PATH`, then run `g0-ir mermaid graph.json`.
//!   `g0-ir` sets `G0_IR_PLUGIN_PROTOCOL`, so the binary answers
//!   `--capabilities` and reads the graph from standard input.
//!
//! ```text
//! cargo build --example external_backend
//! cp target/debug/examples/external_backend ~/.local/bin/g0-ir-mermaid
//! g0-ir mermaid crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json
//! ```

use std::fmt::Write;

use g0_ir::backends::KNOWN_OPSET_VERSIONS;
use g0_ir::{
    Backend, BackendError, BackendOutput, Capabilities, DType, EmitOptions, Graph, Operation,
    WeightStorageDType,
};

struct Mermaid;

impl Backend for Mermaid {
    fn name(&self) -> &str {
        "mermaid"
    }

    fn description(&self) -> &str {
        "emit a Mermaid flowchart"
    }

    fn capabilities(&self) -> Capabilities {
        // A diagram draws any structure, so this backend lists everything this
        // G0-IR version defines. A real code generator lists what it lowers.
        Capabilities::new("mermaid")
            .with_opset_versions(KNOWN_OPSET_VERSIONS)
            .with_operations(Operation::ALL.iter().cloned())
            .with_dtypes(DType::ALL.iter().cloned())
            .with_quantization(true)
            .with_external_weights(WeightStorageDType::ALL.iter().cloned())
            .with_constant_data_required(false)
            .with_multiple_outputs(true)
    }

    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError> {
        // Check here too: a Rust caller may call `emit` without the CLI.
        self.capabilities().check(graph)?;
        let direction = match options.args.as_slice() {
            [] => "TD",
            [flag] if flag == "--left-right" => "LR",
            [other, ..] => {
                return Err(BackendError::Other {
                    backend: "mermaid".into(),
                    message: format!("unexpected argument `{other}`"),
                })
            }
        };
        let mut chart = format!("flowchart {direction}\n");
        for node in &graph.nodes {
            let label = node.name.as_deref().unwrap_or(node.operation.as_str());
            writeln!(chart, "  n{}[\"{}: {}\"]", node.id.0, label, node.operation)
                .expect("write to string");
        }
        for node in &graph.nodes {
            for input in &node.inputs {
                let value = &graph.values[input.0];
                if let Some(producer) = value.producer {
                    writeln!(
                        chart,
                        "  n{} -->|{} {:?}| n{}",
                        producer.0, value.tensor.dtype, value.tensor.shape, node.id.0
                    )
                    .expect("write to string");
                }
            }
        }
        Ok(BackendOutput::Text(chart))
    }
}

fn main() {
    let backend = Mermaid;
    let code = if g0_ir::plugin::is_plugin_invocation() {
        g0_ir::plugin::serve(&backend)
    } else {
        g0_ir::cli::run_with(&[&backend])
    };
    std::process::exit(code);
}
