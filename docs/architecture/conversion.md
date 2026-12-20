+++
product_id: "G0-IR",
+++

# Framework conversion

# `DES-TF-002`: TensorFlow SavedModel interchange

- **Manual Verification:** true
- **Source:** "plugins/tensorflow/README.md"
- **Replaces:** ["DES-TF-003"]

## DES-TF-002: Freeze and specialize TensorFlow signatures

Bind unknown dimensions and order signature keys before freezing captures. Lower typed operations, retain integer constants and externalize eligible floating tensors. Report unsupported nodes before writing the graph.

## DES-TF-003: SavedModel round trip

Export the callable module with its concrete input signature. Reload it for CPU comparison and independently import the saved signature into a new G0-IR executor.

# `DES-XFW-001`: Bidirectional execution comparison

- **Manual Verification:** true
- **Source:** "docs/specifications/conformance.md / PyTorch and TensorFlow conversion tests"

Build independent native models from shared parameters. Convert each source through G0-IR into the other framework. Compare native, converted and Rust results pairwise for four inputs per model in both optimization modes. Require equal output count, shape and float32 dtype, finite values and absolute error at most 1e-5 with no relative tolerance.
