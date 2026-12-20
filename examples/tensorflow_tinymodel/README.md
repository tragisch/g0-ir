# TensorFlow TinyModel

Import a seeded Keras MLP, execute it in G0-IR and generate an equivalent
TensorFlow module.

From the repository root:

```sh
cargo build --locked -p g0-ir -p g0-ir-tensorflow --bins
uv sync --locked --project plugins/tensorflow --python 3.12
export PATH="$PWD/plugins/tensorflow:$PATH"
output=target/examples/tensorflow_tinymodel
mkdir -p "$output"
target/debug/g0-ir import tensorflow --model-script examples/tensorflow_tinymodel/tiny_model.py \
  --inline-weights > "$output/model.g0-ir.json"
target/debug/g0-ir check "$output/model.g0-ir.json"
target/debug/g0-ir run "$output/model.g0-ir.json" --input input_0=1,-2,3,-4
target/debug/g0-ir tensorflow "$output/model.g0-ir.json" > "$output/generated.py"
```

Compare the generated module with the original Keras model:

```sh
PYTHONPATH="examples/tensorflow_tinymodel:$output" plugins/tensorflow/.venv/bin/python - <<'PY'
import tensorflow as tf
from tiny_model import model, example_inputs
from generated import Model

expected = model(*example_inputs, training=False)
actual = Model()(*example_inputs)
tf.debugging.assert_near(actual, expected, atol=1e-5)
print(actual.numpy())
PY
```
