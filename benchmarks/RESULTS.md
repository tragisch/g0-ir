# Core benchmark results (development evidence)

Direct execution is 1.00×. Ratios compare the same workload and round on each
platform. The executor measures runtime graph handling. Generated Rust also
includes kernel specialization and buffer reuse. See the [method](README.md).

Apple M3 (macOS ARM64) and Intel N150 (Ubuntu x86-64), Rust 1.99.1, native CPU
features. Three sessions per platform, five rounds and 500 timed samples per
engine and workload. All four correctness probes passed. Each platform
contributed 345,000 samples (10,110,000 calls).

## Execution overhead

Median paired p50 ratios. The absolute delta is the median paired
executor-minus-direct latency in microseconds. The raw reports also include
p95, other percentiles, allocation counts, preparation phases and PyTorch.

| Workload | M3 executor / delta (µs) | N150 executor / delta (µs) | M3 generated Rust | N150 generated Rust |
| --- | ---: | ---: | ---: | ---: |
| `conv_relu_pool_dense` | 1.33× / +0.607 | 1.05× / +1.563 | 0.91× | 0.96× |
| `delay_three` | 2.58× / +0.197 | 2.96× / +0.273 | 0.27× | 0.40× |
| `tinymodel` | 1.11× / +0.599 | 1.07× / +0.746 | 0.58× | 0.68× |
| `deep_mlp` | 1.01× / +5.375 | 1.01× / +23.968 | 0.68× | 0.43× |
| `text_encoder` | 1.20× / +62.084 | 1.20× / +199.986 | 0.79× | 0.94× |
| `mv_63_17` | 1.39× / +0.108 | 1.26× / +0.144 | 0.65× | 0.70× |
| `mv_512_1024` | 1.00× / +0.126 | 0.99× / -2.462 | 0.54× | 0.49× |
| `mv_1024_1024` | 1.00× / -0.042 | 1.01× / +6.076 | 0.52× | 0.33× |
| `mv_1024_512` | 1.00× / +0.042 | 1.00× / +1.456 | 0.55× | 0.49× |

## Delay Three

The same three-step recurrence, with different tensor widths. The paired
absolute delta stays approximately 0.2 µs on M3 and 0.3 µs on N150. Relative
overhead decreases as the tensors grow.

| Width | M3 ratio / extra ns | N150 ratio / extra ns |
| ---: | ---: | ---: |
| 1 | 2.55× / +210.9 | 2.98× / +270.1 |
| 2 | 2.58× / +196.6 | 2.96× / +273.4 |
| 16 | 2.35× / +198.6 | 2.80× / +275.8 |
| 256 | 1.42× / +190.1 | 1.48× / +298.7 |
| 4096 | 1.04× / +237.0 | 1.03× / +309.0 |

## Measurement notes

Direct and executor modes share the prepared graph and compiled tensor
kernels. The DeepMLP allocator investigation confirmed that independently
prepared weight storage can distort Linux results through heap trimming. The
baseline uses the default allocator and shared preparation. Performance
ratios are hardware-dependent and informational.

## Raw 0.5.0 reports

- M3 [1](results/0.5.0/shared-macos-arm64-run-1.json), [2](results/0.5.0/shared-macos-arm64-run-2.json), [3](results/0.5.0/shared-macos-arm64-run-3.json).
- N150 [1](results/0.5.0/shared-linux-x86-64-run-1.json), [2](results/0.5.0/shared-linux-x86-64-run-2.json), [3](results/0.5.0/shared-linux-x86-64-run-3.json).

The reports record the measurement revision, compiler, source hashes and
individual samples.
