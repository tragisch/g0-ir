# TensorFlow plugin

`g0-ir-import-tensorflow` imports a SavedModel signature or a Python model.
`g0-ir-tensorflow` emits a Python module on standard output. The Rust
backend builds without Python. The frontend and generated models use TensorFlow.
The frontend is pinned to TensorFlow 2.22.0 because variable freezing uses
an internal TensorFlow API.

## Setup

From the repository root, build both binaries in the same directory and
install the isolated Python environment.

```sh
cargo build --locked -p g0-ir -p g0-ir-tensorflow --bins
uv sync --locked --project plugins/tensorflow --python 3.12
export PATH="$PWD/plugins/tensorflow:$PATH"
```

## Import TensorFlow into G0-IR

The launcher uses this plugin's virtual environment when present, otherwise
`python3` on PATH. The CLI writes validated G0-IR JSON v4 to stdout.

```sh
target/debug/g0-ir import tensorflow --builtin tinymodel --weights target/tiny.girw > target/tiny.g0-ir.json
target/debug/g0-ir run target/tiny.g0-ir.json --weights target
target/debug/g0-ir import tensorflow --saved-model saved_model --inline-weights > target/imported.g0-ir.json
```

The default signature is `serving_default`. Use `--signature predict` to
select another signature. Bind unknown dimensions to a concrete shape
with a flag such as `--input-shape features=2,32` for each dynamic input.
Named inputs and outputs follow sorted signature keys. Numbered keys
like `input_0` and `output_10` from this backend follow numeric order.
The graph metadata maps each numbered output to its original key.

For `--model-script model.py`, define `model` and a tuple of `example_inputs`
or a `get_model()` function returning both. Keras models run with
`training=False`. Use trusted files because scripts execute Python and
SavedModels contain executable computations. For example, save this as
`model.py` and run `target/debug/g0-ir import tensorflow --model-script model.py`.

```python
import tensorflow as tf

model = tf.keras.Sequential([
    tf.keras.layers.Dense(8, activation="relu"),
    tf.keras.layers.Dense(2, activation="softmax"),
])
example_inputs = (tf.zeros([1, 4]),)
```

The Python API exposes `export_model(model, example_inputs)` and
`export_saved_model(path, signature="serving_default")` in
[`tensorflow_to_g0_ir.py`](tensorflow_to_g0_ir.py). Both return a dict
and optionally accept `output_path` and `weights_path`. The CLI uses
`--name`, `--weights`, `--inline-weights` and `--external-threshold` like
the PyTorch plugin. By default tensors with at least 4096 elements go to
`<graph name>.girw` in the current directory or beside the `-o` file.
Use `--weights` to choose the package path explicitly when redirecting stdout.

The importer freezes variables at their current values using TensorFlow's
internal `convert_variables_to_constants_v2` helper. Use the locked environment
when reproducing results. It targets static float32 inference with int32
and int64 inputs, including
matrix multiplication, elementwise math, reductions, activations, reshaping,
convolution, pooling, normalization and attention expressed through supported
operations. It converts NHWC and HWIO layouts for G0-IR and preserves the
public tensor shapes. Unsupported operations and unresolved dimensions
produce errors. Control flow and training state are outside this profile.
The importer accepts `tf.gather` with a constant axis and `batch_dims=0`.
Integer constants stay inline and retain their declared width. Mean and sum
reductions use constant axes. Imported graphs can contain other operations
such as `ReduceMax` that the Rust executor supports but the TensorFlow backend
cannot emit yet.

## Generate a TensorFlow module

```sh
target/debug/g0-ir capabilities tensorflow
target/debug/g0-ir tensorflow crates/g0-ir/tests/fixtures/conformance/dense_relu_softmax.g0-ir.json > target/model.py
PYTHONPATH=target plugins/tensorflow/.venv/bin/python -c 'import tensorflow as tf, model; print(model.Model()(tf.ones([2, 4])))'
```

`Model` subclasses `tf.Module`. Its `@tf.function` takes positional tensors
in `Model.INPUTS` order with the shapes and dtypes declared by the graph.
It returns one tensor or a tuple in graph output order. Supply recurrent
state explicitly as ordinary inputs and outputs.

The module makes constant float32 MatMul operands, embedding tables,
convolution filters, biases and normalization scales trainable. It follows Reshape, Expand and
Transpose back to the original parameter. BatchNorm2D uses the supplied
mean and variance for inference and keeps them fixed. Use `--no-optimize`
when training to preserve the original parameters before G0-IR folds
constants.

Inline weights and external float32 `.girw` entries are supported. External
packages are validated and embedded when the module is generated. Relative
packages resolve from the current directory; use `--weights DIR` to select
another directory. Version 2 packages include checksums; version 1 packages
have no checksums to verify. The generated module no longer reads packages at
runtime.

## Export and reload a SavedModel

The generated module exports its current variables and a `serving_default`
signature. Inputs are named `input_0`, `input_1`, … and results are named
`output_0`, `output_1`, … in graph order. For the dense example above, run

```sh
PYTHONPATH=target plugins/tensorflow/.venv/bin/python - <<'PY'
import tensorflow as tf
from model import Model

Model().export("target/dense_saved_model")
loaded = tf.saved_model.load("target/dense_saved_model")
serve = loaded.signatures["serving_default"]
print(serve(input_0=tf.ones([2, 4]))["output_0"])
PY
```

## Backend operations

| Group | G0-IR operations |
| --- | --- |
| Sources and dense layers | Input, Constant, MatMul, Add |
| Elementwise math | Sub, Mul, Div, Neg, Exp, Sqrt, Log, Erf, Abs, Sin, Cos, Pow, Min, Max, Clip |
| Activations | ReLU, Sigmoid, Tanh, SiLU, GELU (exact and tanh), Softmax, MaskedSoftmax |
| Layout and indexing | Reshape, Transpose, Expand, Gather |
| Reductions | ReduceMean, ReduceSum |
| Convolution and pooling | Conv2D, MaxPool2D, AveragePool2D |
| Normalization | BatchNorm2D, LayerNorm, RMSNorm |

Conv2D accepts NCHW activations, OIHW filters, optional bias, groups,
dilation and asymmetric padding. On CPU the generated code splits groups
and inserts zeros between dilated filter samples to support gradients.
Average pooling excludes padding unless `count_include_pad` is true.

Attention blocks use batched MatMul, scaling, Softmax and layout operations.
MaskedSoftmax returns zero for fully masked rows along the specified axis.
The backend accepts static graphs from opsets 1–5. Computation uses float32.
Inputs, constants, layout operations, Gather, Add, Sub and Mul also support
int32 and int64. Gather wraps negative indices once, as in G0-IR. Reductions
accept multiple axes, including negative axes, and default to `keepdims=true`.
Quantization remains unsupported.

## CPU verification

```sh
plugins/tensorflow/.venv/bin/python -m unittest discover -s plugins/tensorflow -v
G0_IR_REQUIRE_BACKENDS=1 cargo test --locked -p g0-ir-tensorflow -- --nocapture
bazel test //plugins/tensorflow:tensorflow_backend_test \
    --test_env=G0_IR_BACKEND_ROOT="$PWD" --test_env=G0_IR_REQUIRE_BACKENDS=1 \
    --nocache_test_results --test_arg=--show-output --test_output=all
```

The Python suite compares independent models with `g0-ir run` and tests
the actual frontend launcher, signature selection and external weights.
The Rust profile test checks all 40 corpus cases without Python. The runtime
tests compare all 23 accepted models both directly and after SavedModel
reload with the Rust reference executor (absolute tolerance `1e-5`). They
reimport those SavedModels into G0-IR and run them again in Rust. They
also check the direct outputs against the corpus manifest with its own
tolerances. Additional tests cover pooling boundaries, fully masked rows,
normalization, multiple outputs, broadcasting, static input signatures,
external weights and gradients. Without the virtual environment,
runtime tests report a skip unless `G0_IR_REQUIRE_BACKENDS` is set.
