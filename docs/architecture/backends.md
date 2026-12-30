+++
product_id: "G0-IR",
+++

# Framework adapters

# `DES-COREAI-001`: Core AI validation and lowering

- **Manual Verification:** true
- **Source:** "plugins/coreai/README.md"
- **Replaces:** ["DES-COREAI-002"]

## DES-COREAI-001: Core AI eligibility

Use the profile for operations, output count and storage. Validate selector and mask uses separately before authoring.

## DES-COREAI-002: Core AI authoring

Lower supported nodes to Python authoring calls. Resolve external float weights when requested. Loading and predicting require the macOS 27 runtime.

# `DES-COREAI-003`: Prepared native inference

- **Manual Verification:** true
- **Source:** "docs/requirements/backends.md / REQ-COREAI-005, REQ-COREAI-006, REQ-COREAI-007"

Keep the Rust emitter and Python authoring path. Add an optional macOS 27 Swift module and runner that load the resulting model, select one named inference function and own its concrete input descriptors and reusable NDArrays. The native session serializes inference calls, validates every input before writing it and returns independently owned results. Use contiguous mutable views for input copies, respecting strides and scalar types. Keep model preparation, buffer accounting, failure recovery and teardown within the plugin. The portable core and emitter build independently of the SDK.

A package-internal invocation boundary allows the native regression test to call the real prepared Core AI function with a missing port after writing a valid request. The execution guard releases on failure, successful calls are counted only after an owned result is validated, and the next valid call overwrites the prepared inputs.

# `DES-COREAI-004`: Model specialization and execution evidence

- **Manual Verification:** true
- **Source:** "docs/requirements/backends.md / REQ-COREAI-008, REQ-COREAI-009"

Expose auto, CPU-only and GPU/Neural Engine preferences at model load. Use platform-supported specialization options and report selected policy, availability, fallback semantics and observable execution events. Reuse prepared resources for the session's model, binding and options. Distinguish declared preferences from observed hardware placement. Measure setup, warm host-to-host inference, data transfers, resource reuse and first call independently using equivalent inputs, weights and numerical acceptance across backends.

# `DES-COREAI-005`: Dynamic dimensions in one prepared session

- **Manual Verification:** true
- **Source:** "docs/requirements/backends.md / REQ-COREAI-010, REQ-COREAI-011"

Runtime graphs reach the Core AI plugin through the runtime version 1 envelope. The plugin lowers the loaded topology with the same code as static graphs but writes `-1` for every port dimension that is not fixed and computes copy-zero Reshape targets with `get_shape`, `slice_` and `concat` on `uint32` pieces. Lowerings that read extents of non-constant values are not allowed for runtime graphs, so placeholder extents never reach emitted constants. Core AI keeps the dimensions dynamic in the authored model. The native session accepts dynamic ports, checks rank, dtype and fixed extents, resolves the dynamic dimensions of each input descriptor for the request and reallocates input storage only when the binding changes. The output descriptor's fixed extents are checked against the result.

# `DES-TORCH-001`: PyTorch module

- **Manual Verification:** true
- **Source:** "plugins/pytorch/README.md"

Reject graphs with state pairs before lowering to a module with positional ports. Classify constants by consumer role. Reconstruct tensors in their declared types.

# `DES-TORCH-002`: PyTorch import

- **Manual Verification:** true
- **Source:** "plugins/pytorch/README.md"

Export the supplied module and sample inputs to ATen, translate operations and assign storage. Merge sampled sizes into a symbolic template before binding.

# `DES-NMLIB-001`: Profile validation and prepared handoff

- **Manual Verification:** true
- **Source:** "plugins/nm_lib/src/lib.rs and plugins/nm_lib/README.md"
- **Replaces:** ["DES-NMLIB-002"]

## DES-NMLIB-001: Check the embedded profile offline

Parse the embedded profile for the named backend and check it against the separate corpus support flags. Review the manifest when the profile changes. Prediction through the optional C session needs separate runtime evidence.

## DES-NMLIB-002: Prepared handoff

Prepare against the committed profile and serialize the chosen graph. Leave package resolution to nm_lib.

# `DES-NMLIB-003`: Native session

- **Manual Verification:** true
- **Source:** "plugins/nm_lib/README.md"

Write a model directory, import through the C API and bind typed ports by name. Copy results out of native storage. Batch prediction and inline export use dedicated C calls.

# `DES-TF-001`: TensorFlow module

- **Manual Verification:** true
- **Source:** "plugins/tensorflow/README.md"

Apply profile and emission constraints before generating a module. Bind arguments and results by position. Derive trainability from operand roles and resolve external tensors during emission.
