# Burn frontend

Optional Rust library that captures one inference call of a
[Burn](https://github.com/tracel-ai/burn) module as a static G0-IR graph.
Burn is pinned to `=0.22.1` with the features `std`, `capture`, `extension`
and `flex` (CPU). The library needs Rust 1.95 or later and has its own Cargo
workspace and Bazel module, so the G0-IR core stays free of Burn.

[Requirements](../../docs/requirements/burn.md) ·
[Design](../../docs/architecture/burn.md) ·
[Dependency licenses](dependency-licenses.csv)

## Use

Add the library as a path dependency of the crate that defines the model and
call `capture` with the inference form of the module, named example inputs
and a closure that runs the model:

```rust
use g0_ir_burn::{capture, Input};

let captured = capture(
    "classifier",
    &model, // created on a non-autodiff device, or `model.valid()`
    vec![Input::float32("image", [1, 1, 28, 28], pixels)],
    |model, ports| {
        let image = ports.float::<4>("image")?;
        ports.output_float("logits", model.forward(image))
    },
)?;
std::fs::write("classifier.json", captured.to_json())?;
// Or move the parameters into a weight package named by module path:
let graph = captured.with_weight_package("out", "classifier.girw")?;
print!("{}", captured.report.to_text());
```

The closure requests every declared input once and declares the outputs in
order. Tensors that it creates use `ports.device()` and become constants.
Errors name the port, the parameter path or the Burn operation and its
position.

**Static shapes.** A captured graph is valid only for the shapes of the example
inputs. Capture again for another batch size. Models with runtime shapes go
through the ONNX or PyTorch frontend.

## Names and parameters

Each module parameter becomes a constant named by its module path, for example
`layers.0.weight` or `norm.running_mean`. A parameter used several times, or
shared between paths, is stored once; the report lists all of its paths and
its Burn `ParamId`. Parameters that the call does not use are listed as unused
and left out of the graph. Other recorded constants are named
`constant:<n>` or `<position>:<operation>.<role>`; module paths contain no
colon. Parameters are matched by Burn tensor identifier, never by value. A
reparameterized weight, such as a LoRA adapter, is rejected by path.

The capture moves a clone of the module to the capture device. Batch-norm
running statistics share storage between clones, so the library puts the
caller's tensors back afterwards, also when the forward closure panics.

## Operation profile

Burn records a call as `burn-ir` operations. Every operation in the table is
lowered to existing G0-IR operations and its shape and dtype are checked
against the recording. Every other operation, variant or attribute is
rejected. `float32` is the only float dtype. Burn's `int32` is widened to
`int64`, the integer type of the reference executor. Negative axes and
indices are already resolved by Burn.

| Burn operation | G0-IR | Restriction |
| --- | --- | --- |
| `Add`, `Sub`, `Mul` and scalar forms | `Add`, `Sub`, `Mul` with a scalar constant | Float and integer, broadcast |
| `Div`, `DivScalar` | `Div` | Float |
| `Neg`, `Abs` | `Neg`, `Abs` | Float; integer as `Sub` from zero and `Where` |
| `Exp`, `Log`, `Sqrt`, `Erf`, `Sin`, `Cos`, `Tanh` | Same operation | Float |
| `Recip` | `Div` of one | Float |
| `PowfScalar`, `PowiScalar` | `Pow` with a scalar constant | Float |
| `Clamp`, `ClampMin`, `ClampMax` | `Clip` | Float |
| `Relu`, `Sigmoid`, `Gelu` | `ReLU`, `Sigmoid`, `GELU` (`approximate = "none"`) | |
| `Softmax` | `Softmax` | Any axis |
| `Matmul`, `Linear` | `MatMul`, optional `Add` | Float |
| `Conv2d` | `Conv2D` | Explicit padding, stride, dilation, groups |
| `MaxPool2d` | `MaxPool2D` | Dilation 1, no ceiling mode |
| `AvgPool2d` | `AveragePool2D` with `count_include_pad` | No ceiling mode |
| `BatchNorm` | `BatchNorm2D` | Rank 4 |
| `LayerNorm` | `LayerNorm` over the last axis | Optional bias |
| `Embedding`, `Select` | `Gather` | Integer indices |
| `Reshape`, `SwapDims`, `Permute`, `Expand` | `Reshape`, `Transpose`, `Expand` | |
| `Slice` | `Slice` | Positive steps |
| `Cat` | `Concat` | |
| `MaskWhere`, `MaskFill` | `Where` | Boolean mask |
| `Pad` | `Pad` | Constant mode |
| `MeanDim`, `SumDim`, `MaxDim`, `MinDim` | `ReduceMean`, `ReduceSum`, `ReduceMax`, `ReduceMin`, kept axis | Float |
| `Mean`, `Sum`, `Max`, `Min` | Reduction over all axes, `Reshape` to `[1]` | Float |
| `ArgMax` | `ArgMax`, kept axis, `Cast` | Float input |
| `Equal`, `NotEqual`, `Greater`, `GreaterEqual`, `Lower`, `LowerEqual` and element forms | `Equal`, `Not`, `Greater`, `GreaterOrEqual`, `Less`, `LessOrEqual` | |
| `And`, `Or`, `Not` | `And`, `Or`, `Not` | Boolean |
| `Cast`, `IntoInt`, `IntoFloat` | `Cast` | Float to integer truncates |
| `Zeros`, `Ones`, `Full` | Constant | |
| `Init`, `Drop` | No node | Recorded values become constants on use |

Rejected, among others: `LeakyRelu`, `LogSoftmax`, `CumSum`, random tensors,
`SliceAssign`, `Gather` and `Scatter` with index tensors, reflect and edge
padding, dilated or ceiling-mode pooling, integer reductions and `ArgMax`,
integer `Matmul`, quantized and reduced-precision dtypes, custom and
distributed operations, and Burn's combined `Attention` operation. Burn's
`MultiHeadAttention` layer itself is supported, because it records the
operations above.

## Trained fixtures

`tests/fixtures` holds four trained models: an MLP with dropout, a CNN with
dropout and batch normalization, and a transformer block with Burn's `MultiHeadAttention`,
`LayerNorm` and a ReLU feed-forward layer, unmasked and with a key padding
mask. Regenerate them with:

```sh
cargo run --locked --release --example trained_fixtures -- tests/fixtures
```

The command trains each model with Adam on fixed synthetic data and seeds,
fails unless every parameter and running statistic changed, captures the
inference form (`model.valid()`) and writes the graph, the capture report and
`<name>-expected.json`: held-out inputs, Burn CPU outputs as the oracle,
tolerances, provenance and the trained running statistics. Repeated runs
produce identical graphs and outputs; only the `ParamId`s in the reports,
which Burn draws at random, differ. `trained_test` runs the saved graphs on
the reference executor and as generated Rust, optimized and unoptimized,
against the saved outputs with `|burn - g0| <= 1e-5 + 1e-4 * |burn|`.

The models and their training live in `examples/models/mod.rs`, shared with
the native comparison below.

## Example: train, export, run without Burn

```sh
python3 plugins/burn/reproduce.py /tmp/burn-evidence
```

From the repository root, this one command trains the four models in Burn on
the CPU, captures them into the given directory, checks that graphs and
expected outputs equal the committed fixtures (byte for byte on macOS ARM64,
where they are generated; elsewhere the same structure with every number
within 1e-2, since training on another CPU rounds differently), builds the
`g0-ir` CLI and runs every graph with `g0-ir run`, which has no Burn
dependency, against the Burn outputs. `evidence.json` records host, compiler
versions, model provenance, seeds, training configuration, the largest
observed difference and fixture drift per model and informative timings: capture time inside
the generator and the median CLI latency, measured separately. A single
graph runs directly:

```sh
g0-ir run tests/fixtures/mlp.json --input x=0.1,0.2,...
```

## Native comparison (macOS ARM64)

`--burn` in the Mantra pilot also runs `tools/mantra/burn.py:native_comparison`.
It retrains the models, runs them on Burn's Metal backend with fusion
(`cargo run --features metal --example burn_native`), and runs the saved
graphs, optimized and unoptimized, on CubeCL (Metal) and on native Core AI
with the CPU-only and the GPU-preferred policy. Every result is compared with
the Burn CPU oracle under the fixture tolerance. Verdicts are pinned:

| Model | Burn Metal | Reference, Rust | CubeCL | Core AI |
| --- | --- | --- | --- | --- |
| MLP | accepted | accepted | accepted | accepted |
| CNN | accepted | accepted | rejected: `Conv2D` | accepted |
| Block | accepted | accepted | accepted | accepted |
| Block with mask | accepted | accepted | rejected: mask `Where` | accepted |

On an Apple M3 with macOS 27.4 the largest difference to Burn CPU was
2.4e-7. Evidence is written to `evidence/burn/native` (local, not tracked).
On other hosts the native case is reported as skipped.

## Test

From this directory:

```sh
cargo test --locked
bazel test --lockfile_mode=error //:capture_test //:operations_test //:parameters_test //:trained_test
```

From the repository root, `--burn` adds these tests and the release checks
(pins, licenses, a core lockfile without Burn) to the traceability pilot:

```sh
bazel run --lockfile_mode=error //tools/mantra:pilot -- --check-release --burn
```

Each test compares the captured graph on the G0-IR reference executor with
the same model on Burn's CPU backend.
