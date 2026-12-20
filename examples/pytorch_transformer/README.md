# PyTorch Transformer encoder

A two-layer encoder with token and positional embeddings, padding masks,
layer normalization and an eight-class projection. Its inputs are token IDs
and a boolean padding mask of shape `[2, 16]`.

Compare the committed model with PyTorch eager using the locked environment:

```sh
uv sync --locked --project plugins/pytorch --python 3.14
uv run --locked --project plugins/pytorch python examples/pytorch_transformer/compare.py --skip-export
uv run --locked --project plugins/pytorch python examples/pytorch_transformer/compare.py --skip-export --backend pytorch
```

Omit `--skip-export` to regenerate the graph and weight package from
[`encoder_model.py`](encoder_model.py). Set `--iterations 0` for a correctness-only
comparison. The optional `--backend nm_lib` requires the
[nm_lib static library](../../plugins/nm_lib/README.md).

See the [G0-IR 0.5.0 benchmark baseline](../../benchmarks/RESULTS.md)
for paired latency measurements.
