# Cross-framework conformance

The canonical graph and tensor corpus ships with G0-IR in
[crates/g0-ir/tests/fixtures/conformance](../../../crates/g0-ir/tests/fixtures/conformance).
Bazel consumers can use `//tools/testing/conformance:corpus`.

The cross-framework suite compares imports and execution across PyTorch,
TensorFlow and the Rust reference and generated code. From the repository root:

```sh
plugins/tensorflow/.venv/bin/python -m unittest discover -s tools/testing/conformance/cross_framework -v
```

Set up both locked plugin environments before running the suite.
