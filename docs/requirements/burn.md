+++
product_id: "G0-IR",
+++

# Burn frontend (0.9)

Import of trained [Burn](https://github.com/tracel-ai/burn) models through `burn-capture`.
The frontend covers static networks only; dynamic shapes are not planned for it.
Stages B0 to B5 are implemented in [`plugins/burn`](../../plugins/burn/README.md) and
verified on macOS ARM64; the Linux run is open.
Design links refer to the [Burn architecture](../architecture/burn.md), which also
records the scope decisions.

# `REQ-BURN-001`: Build an optional Burn frontend library

- **Parents:** ["PRD-009"]
- **Design:** "DES-BURN-001"
- **Source:** "plugins/burn/README.md / Use"
- **Method:** "Integration"
- **Backend:** "Burn frontend"

The frontend is a separate Rust library. Applications that do not import Burn models keep a core without third-party dependencies.

**Acceptance.** Build and test the plugin with locked Cargo and Bazel on macOS ARM64 and Linux x86-64 with a CPU-only Burn configuration. Record the pinned Burn version, features, minimum compiler and dependency licenses. The core workspace builds and tests with its own minimum compiler and no Burn package in its lockfile.

**Open.** Built and tested with locked Cargo and Bazel on macOS ARM64. On Linux x86-64 (Ubuntu 25.04, Rust 1.99.1, Bazel 9.3.3) the locked Cargo tests, the four Bazel targets and the core with Rust 1.85.0 pass and the core lockfile has no Burn package; acceptance awaits review.

# `REQ-BURN-002`: Capture a model with explicit ordered boundaries

- **Parents:** ["PRD-001"]
- **Design:** "DES-BURN-001"
- **Source:** "plugins/burn/README.md / Use"
- **Method:** "Integration"
- **Backend:** "Burn frontend"

A caller captures one inference call of a Burn module and receives a validated static G0-IR graph with the declared input and output order.

**Acceptance.** Capture a model with two inputs of different dtypes and two outputs. Port names, order, shapes and dtypes match the declaration. Two captures of the same model with the same input shapes produce byte-identical canonical JSON, although Burn assigns new tensor identifiers. Unknown, duplicate, undeclared and consumed boundaries return errors that name the affected port. A failed capture leaves the capture device usable for the next one.

## Concrete shapes

**Acceptance.** Capturing the same model with another batch size yields a separate concrete graph. The API and guide state that a captured graph is valid only for its captured input shapes, and execution with another shape is rejected.

# `REQ-BURN-003`: Map a declared operation profile and reject everything else

- **Parents:** ["PRD-005"]
- **Design:** "DES-BURN-002"
- **Source:** "plugins/burn/README.md / Operation profile; docs/specifications/operations.md"
- **Method:** "Conformance"
- **Backend:** "Burn frontend and Reference"

Every captured Burn operation is either converted with equivalent semantics or rejected before output is written.

**Acceptance.** Publish a matrix of supported Burn operations, attributes, ranks and dtypes. Test each supported row against Burn CPU execution with the reference executor, including non-default attributes, broadcast shapes, negative axes where Burn permits them and exact integer and Boolean results. Reject unsupported operations and attribute values with an error naming the Burn operation, its position and the attribute. Cover ceiling-mode and dilated pooling, reflect and edge padding, random, in-place assignment, quantized and custom operations among the rejections. An unknown operation variant is an error.

**Open.** Quantized and custom operations are rejected by the dtype check and the single fallback path; Burn 0.22.1 offers no way to record them on the capture device for a test.

# `REQ-BURN-004`: Preserve parameter identity

- **Parents:** ["PRD-001"]
- **Design:** "DES-BURN-003"
- **Source:** "plugins/burn/README.md / Names and parameters"
- **Method:** "Integration"
- **Backend:** "Burn frontend"

`burn-capture` records parameters as unnamed constants. The frontend restores which module parameter each constant came from.

**Acceptance.** For nested modules, vectors of layers and optional biases, each captured parameter carries its module path as the constant name and weight entry name. The capture report maps each path to its Burn `ParamId`, shape, dtype and graph value. Parameters used several times appear once. Parameters shared between module paths produce one stored tensor, with all paths listed in the report. Constants that are not parameters receive deterministic names distinct from every module path and are marked as such.

## Unmatched parameters

**Acceptance.** Parameters that the captured call does not use are listed in the report and omitted from the graph. A parameter whose recorded value cannot be matched, such as one computed by a reparameterization, returns an error naming its path. The frontend does not match parameters by comparing values.

# `REQ-BURN-005`: Transfer trained parameter bytes unchanged

- **Parents:** ["PRD-003"]
- **Design:** "DES-BURN-003"
- **Source:** "plugins/burn/README.md / Names and parameters; docs/specifications/weights.md"
- **Method:** "Integration"
- **Backend:** "Burn frontend"

Weights are stored inline or in a deterministic `.girw` package without numerical conversion.

**Acceptance.** For `float32` parameters, compare the little-endian bytes of the trained Burn model with the inline constants and with the `.girw` entries. Both forms give identical reference results. Repeated exports of the same model are byte-identical. Unsupported parameter dtypes are rejected by path. A failed export does not leave a graph that refers to a missing or incomplete package.

# `REQ-BURN-006`: Capture inference behavior of trained modules

- **Parents:** ["PRD-002"]
- **Design:** "DES-BURN-001"
- **Source:** "plugins/burn/README.md / Trained fixtures"
- **Method:** "Differential"
- **Backend:** "Burn frontend and Reference"

Training happens in Burn. The captured graph represents the trained model in inference mode.

**Acceptance.** Train a multilayer model containing dropout and batch normalization with fixed data and seed for enough steps to change every trainable parameter and the running statistics. Capture its inference form. The graph contains no dropout, gradient or state-update operation, uses the trained running statistics and matches Burn inference on held-out inputs. Capturing a module on an autodiff device returns an error that explains how to obtain the inference form.

# `REQ-BURN-007`: Compare predictions across backends

- **Parents:** ["PRD-002"]
- **Design:** "DES-BURN-004"
- **Source:** "plugins/burn/README.md / Native comparison (macOS ARM64); docs/specifications/conformance.md"
- **Method:** "Differential"
- **Backend:** "Burn, Reference, Rust, CubeCL and Core AI"

The same trained model gives numerically equivalent predictions in Burn and in the G0-IR backends that accept it.

**Acceptance.** Use a trained MLP, a trained CNN and a trained transformer block with Burn's `MultiHeadAttention`, layer normalization and ReLU, each with fixed held-out inputs. CubeCL accepts the MLP and the unmasked transformer block. Test a masked variant of the block on the other backends. Burn CPU inference is the oracle. Compare Burn Metal with fusion, the reference executor, generated Rust, CubeCL and native Core AI under tolerances fixed before the first comparison run. Pin one accept or reject verdict per model and backend. Rejection must come from the capability check. Record both optimized and unoptimized graphs. Report skipped native backends as skipped.

# `REQ-BURN-008`: Deliver a reproducible import example and evidence

- **Parents:** ["PRD-009"]
- **Design:** "DES-BURN-004"
- **Source:** "plugins/burn/README.md / Example: train, export, run without Burn; docs/verification/release-candidate.md"
- **Method:** "Integration"
- **Backend:** "Burn frontend"

**Acceptance.** A documented example trains a small model in Burn, exports it and runs the result with the `g0-ir` CLI without a Burn dependency at run time. From a clean checkout, one command reproduces the CPU evidence on macOS and Linux. Record versions, model provenance, seeds, training configuration and observed numerical differences. Benchmarks report capture time and prediction latency separately and remain informative.

**Open.** The single command reproduces the CPU evidence on macOS ARM64. On Linux x86-64 training is deterministic but not bit-identical to the macOS fixtures: weights and expected values differ by at most 1.4e-7 (mlp), 7.4e-6 (block, block_masked) and 3.0e-3 (cnn). The command therefore checks bytes only on macOS ARM64 and elsewhere a drift limit of 1e-2; `g0-ir run` matches Burn CPU on Linux within 2.4e-7. Acceptance of the Linux run awaits review.
