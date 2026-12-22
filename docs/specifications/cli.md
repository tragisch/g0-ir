# CLI contract

The CLI reports successful results on stdout and diagnostics on stderr. A
successful command exits with status 0, and a failed command with status 1.

| Command | Result |
| --- | --- |
| `check <graph>` | Validate and print `ok` |
| `json <graph>` | Canonical JSON |
| `optimize <graph>` | Validated optimized JSON |
| `run <graph>` | Execute with typed inputs; print one result per graph output in order |
| `rust <graph>` | Generated Rust source |
| `dot <graph>` | Validated DOT |
| `vex <graph> --out <file>` | Write a VeX document |
| `weights <package>` | Inspect and validate a weight package |
| `capabilities <backend>` | Print the capability profile |
| `import <frontend> [args]` | Invoke a frontend and validate/canonicalize its concrete graph |
| `<backend> <graph>` | Invoke a registered or external backend |

Graph templates take `--dim name=size` bindings. `run` accepts repeated
`--input name=values` or value IDs with comma-separated typed values; omitted
inputs default to zeros or false. `run` resolves relative weights beside the
graph unless `--weights` is supplied. `--no-optimize` skips optimization on
commands that support it. Duplicate singleton flags and misplaced options
are errors. Backend argument forwarding follows `--`. See the
[plugin protocol](plugin-protocol.md) for backend options and streams.

For a [runtime-shape document](runtime-shapes.md), pass each concrete input
shape using `--shape name=extent,...` with `run` and provide its typed
payload through `--input`. Use `check` without shapes to check the loaded
contract, or with shapes to validate a concrete invocation.
`json model.json --shape X=2,4` explicitly produces concrete graph JSON.
Runtime-aware export plugins accept the unspecialized envelope.

[Scan programs](scan-program.md) use the same `run` and `check --shape`
interface with explicit initial carry and sequence input. The `json`
command preserves the region. The ONNX and built-in Rust backends accept
the Scan program and emit the corresponding model or standalone driver.

## DOT and VeX visualization

`g0-ir dot model.g0-ir.json` validates the graph and prints a left-to-right
directed graph. Node and output IDs use the graph indices. Repeated inputs
produce parallel edges with tensor names, types and shapes. Graph names are
normalized to DOT identifiers. Neither visualization needs weight payloads.
See the [export acceptance criteria](../requirements/exports.md).

## VeX documents

`g0-ir vex` requires `--out <file>` and validates before writing. It saves an editable
VeX v2 document. Open the file in VeX to inspect the precomputed layers,
color-coded operations, tensor types and shapes. For a graph template, bind
symbolic dimensions with `--dim N=8`. The output is a single binary file.
It depicts one inference step and omits weight payloads. External weight
packages and a VeX installation are unnecessary for export.

Rust callers can use `g0_ir::emitters::vex::to_vex(&graph)`. The standalone
[`vex-format`](https://github.com/tragisch/vex-format/tree/v0.1.0) crate handles the file format and depends
only on the standard library.

