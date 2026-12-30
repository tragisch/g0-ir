# Plugin protocol and backend interfaces

Protocol version 1. Plugins run as child processes discovered next to the CLI or on `PATH`. G0-IR sets `G0_IR_PLUGIN_PROTOCOL=1`.

## CLI Frontend Plugin (`g0-ir-import-<name>`)

`g0-ir import <name> <args>...` executes `g0-ir-import-<name> <args>...` (found next to `g0-ir` or on `PATH` with `G0_IR_PLUGIN_PROTOCOL=1`), parses its `stdout` as G0-IR JSON, validates concrete graphs, and writes canonical JSON v4 to `stdout`. Symbolic templates and [runtime version 1](runtime-shapes.md) documents are checked and preserved for later specialization or invocation.

Stdin and stderr are inherited; stdout carries exactly one JSON document.

## Backends

### `Backend` Trait

```rust
pub trait Backend {
    fn name(&self) -> &str;          // CLI subcommand: `g0-ir <name> graph.json`
    fn description(&self) -> &str;   // Shown in `g0-ir help`
    fn capabilities(&self) -> Capabilities;
    fn emit(&self, graph: &Graph, options: &EmitOptions) -> Result<BackendOutput, BackendError>;
}
```

- `emit` receives an unvalidated, unoptimized `Graph`. Validate and prepare it using `prepare`, or `prepare_unoptimized` if `options.no_optimize` is true.
- `EmitOptions`: `weights_dir: Option<PathBuf>` (`--weights <dir>`), `args: Vec<String>` (arguments after `--`), and `no_optimize: bool` (`--no-optimize`).
- `BackendOutput::Text(String)`: written to `stdout` (or a single file).
- `BackendOutput::Files(Vec<OutputFile>)`: written below `--out <dir>` (paths must be relative and stay inside `<dir>`).

### `Capabilities`

`g0_ir::Capabilities` declares supported graphs as data (schema: [`spec/capabilities.schema.json`](../../crates/g0-ir/spec/capabilities.schema.json)):

| Field | Meaning |
| --- | --- |
| `backend` | Backend identifier |
| `format_versions` | Accepted JSON format versions (default: all known) |
| `opset_versions` | Accepted `opset_version`s |
| `runtime_versions` | Accepted runtime envelope versions (default: empty, optional) |
| `operations` | Accepted `Operation` variants |
| `dtypes` | Accepted value `DType`s |
| `promoted_dtypes` | DTypes computed in `float32` (default: empty) |
| `supports_quantization` | Allow linearly quantized values |
| `supports_external_weights` | Allow `.girw` references |
| `external_storage_dtypes` | Allowed `.girw` storage dtypes |
| `requires_constant_data` | Require inline or external data on every `Constant` |
| `supports_multiple_outputs` | Allow `outputs.len() > 1` |
| `limits` | Per-operation allowed attributes and `ProfileRule`s (`last_axis`, `bias_required`, `symmetric_pads`, `flatten_to_2d`, `float_inputs`) |

Check order in `capabilities.check(graph)`:
1. Structural validation (`graph.validate()`)
2. `opset_version` and output count
3. Value checks (`dtype`, quantization, constant data, external storage dtype)
4. Node checks (`operation`, attribute limits, `ProfileRule`s)

Serialize profiles with `to_profile_json()` and read them with
`Capabilities::from_profile_json(...)`. The
[profile schema](../../crates/g0-ir/spec/capabilities.schema.json) defines the interchange format. The JSON profile groups the two version lists
under `g0_ir.format_versions` and `g0_ir.opset_versions`; optional runtime
versions appear under `g0_ir.runtime_versions`.

A dual-mode Rust backend uses `plugin::is_plugin_invocation()` to select
`plugin::serve(&backend)` or `cli::run_with(&[&backend])` and returns the
selected exit status.

### External Backend Protocol (`G0_IR_PLUGIN_PROTOCOL=1`)

External backends advertise their capabilities with `--capabilities` and
receive canonical JSON on stdin after G0-IR prepares and checks the graph.

With a weight directory, G0-IR validates referenced packages and preserves
references accepted by the profile. It inlines unsupported unquantized
storage where possible. If `--no-optimize` is forwarded, a Rust plugin must
use `prepare_unoptimized` to skip its own optimization passes.

CLI commands such as `check`, `dot`, `json`, `optimize`, `vex`, `run`,
`weights`, `help`, `capabilities` and `import` are reserved.

`g0-ir <name> <graph.json> [options] [-- <args>...]` invokes `g0-ir-<name>` in two steps:

1. **Capability query (`g0-ir-<name> --capabilities`):**
   - Prints a JSON capability profile (`profile_version: 1`) to stdout and exits with `0`.
   - G0-IR Core validates the input graph, runs generic optimization (unless `--no-optimize` is set), and checks the graph against this profile before invoking step 2.
2. **Code emission (`g0-ir-<name> [--weights <dir>] [--out <dir>] [--no-optimize] [-- <args>...]`):**
   - Reads the validated, optimized G0-IR JSON from **stdin** (unoptimized with `--no-optimize`, which `g0-ir` passes on; Rust backends see it as `EmitOptions::no_optimize`).
   - Writes generated text to **stdout** (or writes files into `<dir>` when `--out <dir>` is passed) and exits with `0`.

A failed capability query, invalid profile, missing plugin or failed emission
fails the CLI. The profile must accept format 4 and the prepared graph before
emission starts. Child diagnostics are inherited on stderr.

Runtime version 1 is passed as a validated, unspecialized envelope only to
plugins advertising that runtime version. The plugin checks dynamic shape
rules and unsupported relationships; static generic optimization is not
applied to the envelope. Legacy plugins require an explicit concrete
specialization. A Rust plugin implements `Backend::emit_runtime`; `plugin::serve`
calls it with the loaded `RuntimeGraph` and the envelope as received, after
`Capabilities::check_runtime` checked operations and dtypes. Binary-file exporters describe their output bundle contract
and report success only after publishing and validating it.

[Scan programs](scan-program.md) use runtime version 2. A capable external
plugin receives the validated region envelope; the core checks the concrete
body against its operation profile before invoking it.

For installation and examples see the [frontend guide](../guides/frontends.md) and [backend guide](../guides/backends.md).
