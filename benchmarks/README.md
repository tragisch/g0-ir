# Inference benchmarks

Measure G0-IR runtime graph handling against direct execution of the same
computations. The [0.5.0 baseline](RESULTS.md) covers thirteen workloads on
Apple M3 and Intel N150, including a recurrent tensor size sweep.

## Run

From the repository root, with the [PyTorch environment](../plugins/pytorch/README.md):

```sh
bazel run --lockfile_mode=error //benchmarks:smoke
plugins/pytorch/.venv/bin/python benchmarks/run.py --output target/benchmarks.json
```

Smoke exercises the CNN and five Delay Three widths using only Rust and the
Python standard library. The full run adds seeded models and matrix products.

## Method

- **Direct (1.00×):** statically scheduled Rust kernel calls with prepared
  graph, inputs, weights and value lifetimes.
- **Executor:** the same graph, weight storage and shared compiled tensor
  kernels, with runtime validation, dispatch and value management.
- **Generated Rust:** standalone code with its own kernel and buffer
  optimizations. PyTorch eager is a supplementary comparison.

Four output probes are checked before timing. Direct and executor outputs
agree exactly. Generated Rust and PyTorch follow the numerical tolerance
in the runner. Five rounds use 50 warm-up calls and 500 timed samples, with
fixed batches for short workloads. Reported p50 and p95 ratios use the
corresponding direct percentile in the same round. Preparation and compilation
are measured separately. All Rust modes use the pinned compiler and native CPU
features. PyTorch uses one CPU thread.

For paired regression analysis, build `//benchmarks:benchmark` from a
compatible revision and pass `--baseline REVISION /path/to/benchmark`.
Compare on the same hardware with identical inputs.

## Verification

The smoke test checks numerical correctness and the measurement protocol.
Mantra specifies functional and architectural acceptance criteria. Timing
ratios and absolute durations are informational on each host. No latency or
speed threshold is a release gate. Store reviewed raw baseline reports under
`results/0.5.0/` and local experiments under `target/`.
