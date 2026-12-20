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
