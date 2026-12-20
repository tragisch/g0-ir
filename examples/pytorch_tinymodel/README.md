# PyTorch TinyModel

Export a seeded two-layer MLP, validate and execute it in G0-IR, and emit
standalone Rust, Core AI authoring code and Graphviz DOT.

From the repository root:

```sh
uv sync --locked --project plugins/pytorch --python 3.14
bash examples/pytorch_tinymodel/run_pipeline.sh
```

The pipeline writes fresh artifacts to `target/examples/pytorch_tinymodel/`.
The committed JSON and weight package are reproducible with the locked
[PyTorch environment](../../plugins/pytorch/README.md).
