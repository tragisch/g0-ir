# CubeCL backend

Optional native Metal plugin for Apple Silicon.

## Install

From this directory (Rust 1.99.1, Bazel 9.3.3, CubeCL 0.11.4):

```sh
bazel build -c opt --lockfile_mode=error //:g0-ir-cubecl //:g0-ir-cubecl-run
./bazel-bin/g0-ir-cubecl --smoke
```

Add `bazel-bin` to PATH to discover and prepare a concrete graph:

```sh
g0-ir capabilities cubecl
g0-ir cubecl model.json --weights weights/ > prepared.json
g0-ir cubecl model.json --weights weights/ --out prepared/ -- --bundle
g0-ir-cubecl-run prepared/graph.json --inputs inputs.json --weights weights/
```

`--bundle` selects the backend files response. Without it, preparation
writes canonical JSON to stdout. External weight references are retained; the runner resolves them when
preparing its session. Omit `--weights` for inline weights.
The runner also accepts `--device-index INDEX`.
The input and output JSON format is an array of invocations containing
ordered tensors, for example two calls with one input each:

```json
[[{"dtype":"float32","shape":[2],"data":[1.0,2.0]}],
 [{"dtype":"float32","shape":[2],"data":[3.0,4.0]}]]
```

The runner executes the prepared graph in one session, applying only backend fusion.
Pass `--no-optimize` to the runner to disable fusion. JSON requires finite values. For typed tensors, including
nonfinite values, use `CubeClSession::prepare(&graph, &EmitOptions::new(), 0)`
and `session.execute(&inputs)` in Rust. Create and execute on the same thread.
An input validation error permits retry; a device error invalidates the session.

## Changing shapes

The Rust API runs a runtime version 1 model, such as an ONNX import with symbolic
dimensions, in one session:

```rust
let model = RuntimeGraph::from_json(&document)?;
let mut session = CubeClRuntimeSession::new(model, &EmitOptions::new(), 0)?;
let outputs = session.execute(&inputs)?; // shapes come from the inputs
```

- Weights are uploaded with the first shape and shared by all later ones.
- The session keeps up to eight shapes ready and drops the least recently used one.
  `with_plan_byte_limit(bytes)` also bounds their buffers, without the weights.
- Kernels take sizes as runtime values, so a new shape compiles nothing once the
  model's few kernel variants exist. Sizes fixed by weights, such as K and N of a
  dense layer or a LayerNorm width, stay compiled in. Warm calls take up to 1.4
  times as long as in a concrete session, MatMul with two variable operands up to 1.9.
- A rejected call leaves the session unchanged. A device error invalidates it.
- Inline weights are also copied in host memory for every retained shape. Use
  `.girw` weights for large models.

The plugin and the runner accept the same model. `g0-ir cubecl model.json` checks
operations, dtypes, ranks and weights when the model is loaded and writes the
envelope unchanged. The runner executes every invocation of its input file in one
runtime session, whatever the shapes:

```sh
g0-ir cubecl model.json --out prepared -- --bundle
g0-ir-cubecl-run prepared/graph.json --inputs calls.json
```

Extents, bounds and zero sizes are checked when an invocation binds its shapes.

## Scan programs

A runtime version 2 [Scan program](../../docs/specifications/scan-program.md)
(one forward axis-0 region with one float32 carry, such as the ONNX
Custom-RNN) runs in a `CubeClScanSession`. Its concrete body is prepared once;
each step runs the body with the current carry and the next sequence element:

```rust
let model = ScanModel::from_json(&document)?;
let mut session = CubeClScanSession::new(model, &EmitOptions::new(), 0)?;
let [carry, samples] = session.execute(&[initial, sequence], budget)?[..] else { unreachable!() };
```

```sh
g0-ir cubecl custom-rnn.json > program.json
g0-ir-cubecl-run program.json --inputs calls.json --budget 1000
```

- Shapes, the declared length and the iteration budget are checked before the
  first step; length zero returns the initial carry and dispatches nothing.
  The runner requires `--budget` for Scan programs.
- The carry returns to the host after every step, and the stacked outputs are
  collected on the host. GPU memory holds the body only, whatever the length.
- The caller's tensors are never modified. A device error invalidates the session.

## Profile and resources

- Static contiguous FP32, rank 0–4, positive extents.
- Rank-2 to rank-4 MatMul with batch broadcasting, Add/Mul/Div with broadcasting, ReLU,
  Tanh (exact ±1 beyond |x| > 9, NaN preserved), Reshape, Transpose, stable last-axis Softmax, ReduceSum/Mean with axes and keepdims.
- LayerNorm over one or more trailing axes with optional scale and bias. Each
  normalized row runs in one GPU invocation, so normalizing a large tensor over all
  axes is not parallel. A subnormal epsilon is raised to the smallest normal FP32 value.
- Metal flushes subnormal FP32 values (magnitude below about 1.18e-38) to signed zero,
  as operands and as results. Dividing by such a value gives infinity or NaN, unlike
  the reference executor.
- Unmasked multi-head transformer blocks with ReLU feed-forward layers, also with
  symbolic batch and sequence size from ONNX and from PyTorch templates. Attention
  masks, GELU and token embeddings (integer `Gather`) are rejected; compute
  embeddings first.
- ONNX `Relu`, imported as `Where(Less(x, 0), 0, x)`, runs as one ReLU that keeps
  NaN. A public ONNX `Identity`, imported as `Where(c, x, x)` with a constant
  scalar `bool`, runs as a copy. `Less`, `Where` and `bool` are accepted only in
  these forms.
- Multiple inputs/outputs, inline and GIRW constants.
- Persistent dispatches and memory slots; weights upload once. Only ordered
  graph outputs are copied to the host. Eligible MatMul/Add/ReLU chains fuse
  into one dispatch, eliminating two temporary values.
- `--no-optimize` or `EmitOptions::with_no_optimize(true)` skips generic optimization and fusion.
- Explicit layouts, state, unsupported dtypes/ranks, zero extents and
  quantization are rejected.

The optional plugin builds independently of the portable core.
