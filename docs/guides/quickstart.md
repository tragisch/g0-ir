# Quickstart — your first model

Install the CLI using the [installation guide](installation.md). In an empty
directory save this complete G0-IR v4 document as `first.g0-ir.json`.
It describes a ReLU operation on a two-element float32 tensor.

```json
{
  "format_version": 4,
  "opset_version": 1,
  "name": "first_model",
  "metadata": {},
  "inputs": [0],
  "outputs": [1],
  "values": [
    {"id": 0, "name": "x", "producer": 0,
     "tensor": {"dtype": "float32", "shape": [2], "layout": null, "quantization": null, "name": "x"}, "data": null},
    {"id": 1, "name": "y", "producer": 1,
     "tensor": {"dtype": "float32", "shape": [2], "layout": null, "quantization": null, "name": "y"}, "data": null}
  ],
  "nodes": [
    {"id": 0, "name": "x", "operation": "Input", "inputs": [], "outputs": [0], "attributes": {}, "metadata": {}},
    {"id": 1, "name": "relu", "operation": "ReLU", "inputs": [0], "outputs": [1], "attributes": {}, "metadata": {}}
  ]
}
```

Values describe the tensors; nodes describe the operations that produce them.
The `inputs` and `outputs` arrays contain value IDs in call and result order.
IDs are contiguous. Optional metadata, names and layout fields have defaults
or null values as described in the [JSON specification](../../crates/g0-ir/spec/g0-ir-json.md#document).

## Validate and execute

```sh
g0-ir check first.g0-ir.json
g0-ir run first.g0-ir.json --input x=-2,3
```

Expected output:

```text
ok
y (float32 [2]): [0, 3]
```

ReLU replaces negative elements with zero. To observe an input error, supply
only one element using `g0-ir run first.g0-ir.json --input x=3`.
The command exits with status 1 and reports `input value v0 has 1 elements, expected 2`.

## Generate standalone code and visualize

```sh
g0-ir rust first.g0-ir.json > first.rs
rustc --edition 2021 --crate-type lib first.rs
g0-ir dot first.g0-ir.json > first.dot
g0-ir vex first.g0-ir.json --out first.vex
```

The first command emits Rust source, and the compiler produces `libfirst.rlib`
using only the standard library. The DOT file begins `digraph first_model`
and contains the input, ReLU and output nodes. The VeX command creates the
binary `first.vex` document. Successful generation and compilation can be silent.

With Graphviz installed, `dot -Tpng first.dot > first.png` creates an image.
With VeX installed, open `first.vex` to inspect the editable graph.

Next try the [Rust API](https://docs.rs/g0-ir), [a framework model](frontends.md),
or the [CLI guide](cli.md). See [troubleshooting](troubleshooting.md) for errors.
