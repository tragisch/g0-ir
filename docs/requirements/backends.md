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

**Acceptance.** Round-trip the profile, reject a second output and distinguish the seven profile from the four backend rejections in the current 40-case corpus.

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

**Acceptance.** Compare all 29 accepted cases, integer gather indices and boolean masks against expected results.

# `REQ-COREAI-005`: Expose an optional native runtime

- **Parents:** ["PRD-009"]
- **Design:** "DES-COREAI-003"
- **Source:** "plugins/coreai/README.md / Native inference on Apple Silicon"
- **Method:** "Integration"
- **Backend:** "Core AI"

**Acceptance.** Build the optional native Swift module and runner with Bazel on macOS 27 and load an authored model without a Python runtime. Run two typed input requests in one process. Test unavailable SDK, missing model/function, invalid request framing and error exit. Preserve the existing CLI emitter, capability query, Python authoring and runner. Portable core and emitter build and tests on macOS and Linux require no Swift/Core AI SDK.

# `REQ-COREAI-006`: Execute the existing typed profile natively

- **Parents:** ["PRD-002"]
- **Design:** "DES-COREAI-003"
- **Source:** "plugins/coreai/README.md / Native inference on Apple Silicon"
- **Method:** "Conformance"
- **Backend:** "Core AI"

**Acceptance.** Execute all 29 accepted cases in the current 40-case corpus through the native path against existing typed reference expectations. Preserve names, shapes, dtype, single output, explicit half types, integer selector and boolean mask roles. Reject the existing eleven unsupported cases before dispatch. Include multiple named inputs, noncontiguous outputs, explicit and default optimization modes, external FP32 weights and missing/corrupt weight packages. Check finite expected results, existing floating tolerances and exact nonfloating results. Report unsupported concrete attention cases explicitly.

# `REQ-COREAI-007`: Reuse prepared model and tensor resources

- **Parents:** ["PRD-006"]
- **Design:** "DES-COREAI-003"
- **Source:** "plugins/coreai/README.md / Native inference on Apple Silicon"
- **Method:** "Integration"
- **Backend:** "Core AI"

**Acceptance.** Prepare one model/function and input storage once. Execute 1,000 alternating valid inputs including zeros through the same session and compare with independent reference outputs. Hold earlier outputs across calls and verify independence. Count owned logical input allocations, preparations and resources, verify bounded session memory, distinct session isolation, validation before mutation, failure/retry and deterministic teardown. Exercise serialized concurrent requests according to the session contract. Distinguish OS specialization and allocator caches from owned resources.

# `REQ-COREAI-008`: Configure and diagnose compute specialization

- **Parents:** ["PRD-005"]
- **Design:** "DES-COREAI-004"
- **Source:** "plugins/coreai/README.md / Native inference on Apple Silicon"
- **Method:** "Integration"
- **Backend:** "Core AI"

**Acceptance.** Load the same dense and multilayer FP32 models using auto, CPU-only and each available GPU/Neural Engine preference. Verify correct results under the existing tolerance, available-kind diagnostics and explicit failure for unsupported requests. Verify explicit preferences describe potential fallback and separate the requested policy from any observed execution events. Preserve the chosen policy across repeated calls and prevent reuse of prepared resources for incompatible model, binding or options.

# `REQ-COREAI-009`: Establish reproducible native execution evidence

- **Parents:** ["PRD-006"]
- **Design:** "DES-COREAI-004"
- **Source:** "plugins/coreai/README.md / Native inference on Apple Silicon"
- **Method:** "Integration"
- **Backend:** "Core AI"

**Acceptance.** Compare the existing Python runtime, native Core AI, generated Rust and CubeCL on identical dense and multilayer inputs and weights and on concrete attention where supported. Use four rotating process rounds of at least 100 valid warm observations for each measured path. Report model and function preparation, first call, warm host-to-host p50/p95/p99, input and output copies, owned allocations, numerical errors and valid counts. Publish raw artifacts, environment, options, limitations and a separate runner timing where applicable. Use the paired performance targets in the implementation plan for release review.

# `REQ-COREAI-010`: Emit runtime graphs with dynamic dimensions

- **Parents:** ["PRD-005"]
- **Design:** "DES-COREAI-005"
- **Source:** "plugins/coreai/README.md / Dynamic dimensions; docs/specifications/runtime-shapes.md"
- **Method:** "Conformance"
- **Backend:** "Core AI"

**Acceptance.** The Core AI plugin advertises runtime version 1. For a runtime graph it emits authoring code whose symbolic port dimensions are dynamic and whose copy-zero Reshape targets are computed from the input shape. Runtime graphs whose dimensions are all fixed emit the same code as their specialization. Operations whose lowering needs runtime extents, or that have no runtime shape rule (Slice to the end of a runtime axis, Pad, Expand, padded pooling, Reshape with `-1` beside runtime entries), are rejected with the node and reason before any code is written; each rejection is pinned by a test. Port dimensions that a runtime graph derives from runtime dimensions are dynamic as well. Runtime version 2 stays rejected.

# `REQ-COREAI-011`: Run changing bindings in one native session

- **Parents:** ["PRD-006"]
- **Design:** "DES-COREAI-005"
- **Source:** "plugins/coreai/README.md / Dynamic dimensions; docs/specifications/runtime-shapes.md"
- **Method:** "Integration"
- **Backend:** "Core AI"

**Acceptance.** Prepare the dynamic transformer from ONNX and from PyTorch once and run (B, S) = (1, 3), (4, 7), (2, 1), (1, 3) through the same native session and runner process. Compare each result with the reference executor under a tolerance fixed before the first run, and the repeated binding bit-exactly with its first run. Report the output shape per call. Reject wrong rank, dtype or fixed extent before any input is written, and keep the session usable after a rejected request and after a Core AI runtime failure. Input storage follows the current binding, so owned bytes are bounded by the largest binding in use; count preparations, allocations and successful calls.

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
