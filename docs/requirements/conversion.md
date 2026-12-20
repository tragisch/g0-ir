+++
product_id: "G0-IR",
+++

# Framework conversion

# `REQ-TF-005`: TensorFlow signature and model import

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-002"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Differential"
- **Backend:** "TensorFlow"
- **Replaces:** ["REQ-TF-008"]

## REQ-TF-005: Import a named SavedModel signature

Resolve named inputs and outputs after binding symbolic dimensions.

**Acceptance.** Reject an absent signature and unbound batch. Bind predict to two rows, check input order a then z and output keys raw then scores. Resolve the saved variables from the package and compare both outputs.

## REQ-TF-008: Import Keras and scripted computations

Preserve supported spatial, batched and normalization computations.

**Acceptance.** Compare SAME convolution with batch normalization, transposed batched products, layer normalization, SiLU and fully masked rows with TensorFlow at absolute tolerance 1e-5.

# `REQ-TF-006`: Export and reimport SavedModel

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-002"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Differential"
- **Backend:** "TensorFlow"

Preserve accepted computations across SavedModel export, reload and import.

**Acceptance.** For every accepted corpus case compare direct and reloaded CPU results with Rust. Execute the reimported graph with the original inputs and compare ordered shapes and values.

# `REQ-TF-007`: Preserve integer lookup semantics

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-002"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Differential"
- **Backend:** "TensorFlow"

Keep index types and integer tables exact.

**Acceptance.** Exercise int32 and int64 IDs, negative axis Gather and reductions. Compare a transposed int64 table containing 2⁵⁴ + 1 exactly and require no floating package.

# `REQ-TF-009`: Reproduce a TensorFlow package

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-002"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Differential"
- **Backend:** "TensorFlow"

Preserve the frozen parameters of the seeded builtin across CLI and library import.

**Acceptance.** Compare both weight packages byte for byte and execute both graphs against the original dense model.

# `REQ-TF-010`: Diagnose unsupported TensorFlow inputs

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-002"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Integration"
- **Backend:** "TensorFlow"

Reject unsupported operations, types and Gather modes explicitly.

**Acceptance.** Identify Floor, float64 and batch_dims in diagnostics. Leave no graph for the failed exports.

# `REQ-TORCH-006`: PyTorch conversion semantics and storage

- **Parents:** ["PRD-005"]
- **Design:** "DES-TORCH-002"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Differential"
- **Backend:** "PyTorch"
- **Replaces:** ["REQ-TORCH-007", "REQ-TORCH-008"]

## REQ-TORCH-006: Import typed PyTorch computations

Preserve supported PyTorch computations in compiled Rust.

**Acceptance.** Compare inline MLP, shape and reduction operations, CNN, attention, masked transformer, encoder and opset 5 clipping and ArgMax with the native model. Reject an unsupported operation.

## REQ-TORCH-007: Preserve PyTorch weight precision

Retain float64 for double models and store large parameter matrices at the declared width.

**Acceptance.** Check external 64 by 96 weights and inline small tensors, double storage length and compiled double results against PyTorch.

## REQ-TORCH-008: Specialize PyTorch dimensions

Export symbolic batch and derived dimension expressions only where representable.

**Acceptance.** Execute bound dense and attention templates and a derived N*4+1 shape. Reject missing bindings and unsupported dimension dependencies.

# `REQ-XFW-001`: Bidirectional framework conversion

- **Parents:** ["PRD-005"]
- **Design:** "DES-XFW-001"
- **Source:** "docs/specifications/conformance.md / PyTorch and TensorFlow conversion tests"
- **Method:** "Differential"
- **Backend:** "PyTorch and TensorFlow"
- **Replaces:** ["REQ-XFW-002", "REQ-XFW-003"]

## REQ-XFW-001: Convert parameterized models both ways

Preserve dense and embedding computations through G0-IR in both directions.

**Acceptance.** Require external weight packages, int64 embedding IDs, Gather and both reductions. Compare all four inputs per model and both optimization modes under the shared conversion criteria.

## REQ-XFW-002: Convert spatial models both ways

Preserve spatial computations in both conversion directions.

**Acceptance.** Compare the CNN and grouped dilated convolution on four input sets in both modes under the shared conversion criteria.

## REQ-XFW-003: Convert attention and residual models both ways

Preserve multiple inputs, residual paths and broadcasting in both conversion directions.

**Acceptance.** Compare attention, residual and broadcast results for four input sets in both modes under the shared conversion criteria.
