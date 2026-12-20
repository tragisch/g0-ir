# CLI guide

Install the CLI as described in the [installation guide](installation.md).
Run `g0-ir --help` for the available commands. For Bazel, use
`bazel run //:g0-ir --` and absolute paths to local inputs and outputs.

```bash
g0-ir check graph.json
g0-ir json graph.json
g0-ir optimize graph.json
g0-ir run graph.json --input input=1.0,2.0
# For external weights, add --weights weights_dir
g0-ir rust template.json --dim N=8 > graph.rs   # bind symbolic dimensions
g0-ir weights weights.girw
g0-ir dot graph.json > graph.dot
g0-ir vex "$PWD/graph.json" --out "$PWD/model.vex"
g0-ir rust graph.json > graph.rs
g0-ir capabilities rust
```

## Visualize a graph

Generate DOT and render it with Graphviz, or open a `.vex` file in VeX:

```sh
g0-ir dot graph.json > graph.dot
dot -Tpng graph.dot > graph.png
g0-ir vex graph.json --out model.vex
```

See the [visualization contract](../specifications/cli.md).

### External Plugins

See [`plugins/README.md`](../../plugins/README.md) for the unified plugin architecture and authoring guide.

```bash
# Frontend plugin (g0-ir-import-<name> on PATH)
PATH="plugins/pytorch:$PATH" uv run --project plugins/pytorch --locked g0-ir import pytorch --builtin tinymodel --inline-weights > tinymodel.g0-ir.json
PATH="plugins/tensorflow:$PATH" uv run --project plugins/tensorflow --locked g0-ir import tensorflow --saved-model saved_model > model.g0-ir.json

# Backend plugins (g0-ir-<name> on PATH)
g0-ir coreai graph.json
g0-ir pytorch graph.json --out out_dir
g0-ir tensorflow graph.json > model.py
g0-ir nm_lib graph.json
```
