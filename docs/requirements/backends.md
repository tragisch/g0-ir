+++
product_id: "G0-IR",
+++

# Framework adapters

# `REQ-COREAI-001`: Constrain Core AI graphs

- **Parents:** ["PRD-005"]
- **Design:** "DES-COREAI-001"
- **Source:** "plugins/coreai/README.md"
- **Method:** "Conformance"
- **Backend:** "Core AI"

Admit the supported operations from opsets 1 through 3 with one output and valid value roles.

**Acceptance.** Round-trip the profile, reject a second output and distinguish the seven profile from the two role rejections in the corpus.

# `REQ-COREAI-002`: Core AI authoring and weight preparation

- **Parents:** ["PRD-005"]
- **Design:** "DES-COREAI-001"
- **Source:** "plugins/coreai/README.md"
- **Method:** "Integration"
- **Backend:** "Core AI"
- **Replaces:** ["REQ-COREAI-003"]

## REQ-COREAI-002: Author a Core AI program

Emit executable authoring operations with constants and explicit axes.

**Acceptance.** Inspect the MLP operations and constants and check a nondefault softmax axis.

## REQ-COREAI-003: Prepare Core AI weights

Resolve external float32 weights and honor optimization selection.

**Acceptance.** Require a resolver for external weights, inline the data and retain an unfused expression when requested.

# `REQ-COREAI-004`: Run Core AI models

- **Parents:** ["PRD-005"]
- **Design:** "DES-COREAI-001"
- **Source:** "plugins/coreai/README.md"
- **Method:** "Integration"
- **Backend:** "Core AI"

Load authored models on macOS 27 and predict with typed inputs.

**Acceptance.** Compare all 31 accepted cases, integer gather indices and boolean masks against expected results.

# `REQ-TORCH-001`: Select PyTorch graphs

- **Parents:** ["PRD-005"]
- **Design:** "DES-TORCH-001"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Conformance"
- **Backend:** "PyTorch"

Reject stateful graphs and packed quantization before execution.

**Acceptance.** Reject exactly `delay_one`, `delay_three` and `packed_int8` in the corpus and reject a quantized graph.

# `REQ-TORCH-002`: Typed PyTorch modules and parameter roles

- **Parents:** ["PRD-005"]
- **Design:** "DES-TORCH-001"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Integration"
- **Backend:** "PyTorch"
- **Replaces:** ["REQ-TORCH-003"]

## REQ-TORCH-002: Execute typed PyTorch modules

Return each declared result of a stateless graph in order.

**Acceptance.** Compare all 37 accepted cases including half weights. Compare text encoder logits with the executor.

## REQ-TORCH-003: Classify PyTorch parameters

Train learned tensors and register nontrainable constants as buffers.

**Acceptance.** Inspect parameter names and the scale buffer, train a step and compare text encoder parameter counts.

# `REQ-TORCH-004`: PyTorch import and weight packaging

- **Parents:** ["PRD-005"]
- **Design:** "DES-TORCH-002"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Integration"
- **Backend:** "PyTorch"
- **Replaces:** ["REQ-TORCH-005"]

## REQ-TORCH-004: Import PyTorch models

Translate a builtin or scripted module from ATen to G0-IR.

**Acceptance.** Validate the inline tinymodel with softmax. Execute a scripted linear model after binding a symbolic batch to five.

## REQ-TORCH-005: Package PyTorch weights

Use the default 4096 element threshold for float32 unless inline storage is requested.

**Acceptance.** Read a 64 by 64 matrix from the package with the smaller bias inline. Check all 320 scores and keep the larger builtin inline on request.

# `REQ-NMLIB-001`: Match the corpus support manifest

- **Parents:** ["PRD-005"]
- **Design:** "DES-NMLIB-001"
- **Source:** "plugins/nm_lib/src/nm_lib.profile.json and crates/g0-ir/tests/fixtures/conformance/manifest.json"
- **Method:** "Conformance"
- **Backend:** "nm_lib profile"

The committed profile must predict the declared support of each corpus graph before handoff.

**Acceptance.** Require acceptance for each supported case and a profile rejection for each unsupported case. Compare the total accepted count with the manifest.

# `REQ-NMLIB-002`: Emit prepared JSON

- **Parents:** ["PRD-005"]
- **Design:** "DES-NMLIB-001"
- **Source:** "plugins/nm_lib/README.md"
- **Method:** "Integration"
- **Backend:** "nm_lib"

Emit canonical JSON for the requested preparation mode.

**Acceptance.** Check dead node removal and preservation. Reject emitter arguments and a caller supplied weights directory.

# `REQ-NMLIB-003`: Native session and batch prediction

- **Parents:** ["PRD-005"]
- **Design:** "DES-NMLIB-003"
- **Source:** "plugins/nm_lib/README.md"
- **Method:** "Integration"
- **Backend:** "nm_lib"
- **Replaces:** ["REQ-NMLIB-004", "REQ-NMLIB-005"]

## REQ-NMLIB-003: Load a model directory

Keep model weights packaged and preserve the declared input shape.

**Acceptance.** Load the directory through the C API, predict two scores and reject short input.

## REQ-NMLIB-004: Predict the supported corpus

Resolve named typed inputs in an imported session.

**Acceptance.** Execute every profile acceptance and compare flattened results with each case tolerance.

## REQ-NMLIB-005: Predict partial batches

Return predictions in example order across a batch boundary.

**Acceptance.** Compare five examples in a batch-four model against a reference batch and the repeated first row.

# `REQ-NMLIB-006`: Export a native model

- **Parents:** ["PRD-005"]
- **Design:** "DES-NMLIB-003"
- **Source:** "plugins/nm_lib/README.md"
- **Method:** "Integration"
- **Backend:** "nm_lib"

Export a self-contained graph after native import.

**Acceptance.** Read the exported JSON and reproduce the original scores without a package resolver.

# `REQ-TF-001`: Select TensorFlow graphs

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-001"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Conformance"
- **Backend:** "TensorFlow"

Check the static subset and complete unique input bindings before execution.

**Acceptance.** Pin the 23 accepted cases. Reject missing or duplicate inputs and invalid group and pooling options.

# `REQ-TF-002`: TensorFlow CPU execution and ordered ports

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-001"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Integration"
- **Backend:** "TensorFlow"
- **Replaces:** ["REQ-TF-003"]

## REQ-TF-002: Run TensorFlow on CPU

Execute every accepted corpus graph against the reference.

**Acceptance.** Compare typed results in order with the corpus and Rust executor.

## REQ-TF-003: Preserve TensorFlow ports

Preserve argument and output order through lowering.

**Acceptance.** Check broadcast and multi-output expressions plus gather and reductions against Rust.

# `REQ-TF-004`: Train TensorFlow variables

- **Parents:** ["PRD-005"]
- **Design:** "DES-TF-001"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Integration"
- **Backend:** "TensorFlow"

Expose trainable weights according to operation role, including external dense weights.

**Acceptance.** Check variable counts and gradients for grouped convolution and normalization. Require a training step to reduce dense loss.
