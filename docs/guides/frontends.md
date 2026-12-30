# Frontend development

## Frontends

### 1. G0-IR JSON (Language-neutral)

Emit a document conforming to [`spec/g0-ir-json.md`](../../crates/g0-ir/spec/g0-ir-json.md) and [`spec/g0-ir-json.schema.json`](../../crates/g0-ir/spec/g0-ir-json.schema.json). Store large weights in `.girw` packages ([weight packages](../specifications/weights.md#girw-weight-packages-v2)).

```bash
g0-ir check model.g0-ir.json
g0-ir json model.g0-ir.json > canonical.g0-ir.json
```

### 2. Rust Builder API

Use the [Rust API](https://docs.rs/g0-ir) to construct and validate
a graph, then serialize it with `g0_ir::serialization::json::to_json`.

### 3. CLI Frontend Plugin (`g0-ir-import-<name>`)

`g0-ir import <name> <args>...` executes `g0-ir-import-<name> <args>...` (found next to `g0-ir` or on `PATH` with `G0_IR_PLUGIN_PROTOCOL=1`), parses its `stdout` as G0-IR JSON, validates the graph, and writes canonical JSON v4 to `stdout` for concrete graphs. Templates are preserved for later specialization.

See the [plugin examples](../../plugins/README.md) and [protocol](../specifications/plugin-protocol.md).

## Convert an existing PyTorch model

From the repository root, follow the [installation guide](installation.md#frontend-developers).
With the PyTorch frontend on `PATH`, start with the bundled example with inline weights:

```sh
uv run --project plugins/pytorch --locked g0-ir import pytorch --builtin tinymodel --inline-weights > tinymodel.g0-ir.json
g0-ir check tinymodel.g0-ir.json
g0-ir rust tinymodel.g0-ir.json > tinymodel.rs
```

`check` prints `ok`. The final command creates standalone Rust source when
that graph meets the Rust profile. To convert your own PyTorch model, follow
the [model script and example inputs workflow](../../plugins/pytorch/README.md#cli-usage).
For TensorFlow, see the [SavedModel and Python model workflow](../../plugins/tensorflow/README.md#import-tensorflow-into-g0-ir).
Use the [capability matrix](capabilities.md) to choose an output target and
read [plugin safety](backends.md#plugin-safety) before executing model scripts.
