+++
product_id: "G0-IR",
+++

# Retired record identities

Historical identifiers remain available to Mantra. Follow the successor links to the active criteria and design.

# `REQ-COREAI-003`: Prepare Core AI weights

- **Parents:** ["PRD-008"]
- **Design:** "DES-COREAI-002"
- **Source:** "plugins/coreai/README.md"
- **Method:** "Integration"
- **Backend:** "Core AI"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-COREAI-002](backends.md#req-coreai-002-core-ai-authoring-and-weight-preparation).

**Acceptance.** See the [original criterion](backends.md#req-coreai-003-prepare-core-ai-weights) in the active record.

# `REQ-TORCH-003`: Classify PyTorch parameters

- **Parents:** ["PRD-008"]
- **Design:** "DES-TORCH-001"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Integration"
- **Backend:** "PyTorch"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-TORCH-002](backends.md#req-torch-002-typed-pytorch-modules-and-parameter-roles).

**Acceptance.** See the [original criterion](backends.md#req-torch-003-classify-pytorch-parameters) in the active record.

# `REQ-TORCH-005`: Package PyTorch weights

- **Parents:** ["PRD-008"]
- **Design:** "DES-TORCH-002"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Integration"
- **Backend:** "PyTorch"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-TORCH-004](backends.md#req-torch-004-pytorch-import-and-weight-packaging).

**Acceptance.** See the [original criterion](backends.md#req-torch-005-package-pytorch-weights) in the active record.

# `REQ-NMLIB-004`: Predict the supported corpus

- **Parents:** ["PRD-008"]
- **Design:** "DES-NMLIB-003"
- **Source:** "plugins/nm_lib/README.md"
- **Method:** "Integration"
- **Backend:** "nm_lib"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-NMLIB-003](backends.md#req-nmlib-003-native-session-and-batch-prediction).

**Acceptance.** See the [original criterion](backends.md#req-nmlib-004-predict-the-supported-corpus) in the active record.

# `REQ-NMLIB-005`: Predict partial batches

- **Parents:** ["PRD-008"]
- **Design:** "DES-NMLIB-003"
- **Source:** "plugins/nm_lib/README.md"
- **Method:** "Integration"
- **Backend:** "nm_lib"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-NMLIB-003](backends.md#req-nmlib-003-native-session-and-batch-prediction).

**Acceptance.** See the [original criterion](backends.md#req-nmlib-005-predict-partial-batches) in the active record.

# `REQ-TF-003`: Preserve TensorFlow ports

- **Parents:** ["PRD-008"]
- **Design:** "DES-TF-001"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Integration"
- **Backend:** "TensorFlow"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-TF-002](backends.md#req-tf-002-tensorflow-cpu-execution-and-ordered-ports).

**Acceptance.** See the [original criterion](backends.md#req-tf-003-preserve-tensorflow-ports) in the active record.

# `REQ-CAP-002`: Legacy defaults

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-001"
- **Source:** "crates/g0-ir/src/backends/capabilities.rs / Capabilities"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CAP-001](capabilities.md#req-cap-001-capability-profile-interchange-and-validation).

**Acceptance.** See the [original criterion](capabilities.md#req-cap-002-legacy-defaults) in the active record.

# `REQ-CAP-003`: Invalid declarations

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-001"
- **Source:** "crates/g0-ir/spec/capabilities.schema.json"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CAP-001](capabilities.md#req-cap-001-capability-profile-interchange-and-validation).

**Acceptance.** See the [original criterion](capabilities.md#req-cap-003-invalid-declarations) in the active record.

# `REQ-CAP-005`: Constant and storage policy

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-002"
- **Source:** "crates/g0-ir/src/backends/capabilities.rs / Capabilities"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CAP-004](capabilities.md#req-cap-004-capability-eligibility-and-diagnostics).

**Acceptance.** See the [original criterion](capabilities.md#req-cap-005-constant-and-storage-policy) in the active record.

# `REQ-CAP-006`: Convolution limits

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-002"
- **Source:** "crates/g0-ir/src/backends/capabilities.rs / Capabilities"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CAP-004](capabilities.md#req-cap-004-capability-eligibility-and-diagnostics).

**Acceptance.** See the [original criterion](capabilities.md#req-cap-006-convolution-limits) in the active record.

# `REQ-CAP-007`: Shape and operand rules

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-002"
- **Source:** "crates/g0-ir/src/backends/capabilities.rs / Capabilities"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CAP-004](capabilities.md#req-cap-004-capability-eligibility-and-diagnostics).

**Acceptance.** See the [original criterion](capabilities.md#req-cap-007-shape-and-operand-rules) in the active record.

# `REQ-CLI-003`: Options and diagnostics

- **Parents:** ["PRD-008"]
- **Design:** "DES-CLI-001"
- **Source:** "crates/g0-ir/src/cli/mod.rs / run_args"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CLI-002](cli.md#req-cli-002-graph-command-options-and-diagnostics).

**Acceptance.** See the [original criterion](cli.md#req-cli-003-options-and-diagnostics) in the active record.

# `REQ-CLI-006`: Backend registry

- **Parents:** ["PRD-008"]
- **Design:** "DES-CLI-001"
- **Source:** "docs/specifications/plugin-protocol.md / Backends"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CLI-001](cli.md#req-cli-001-command-discovery-and-process-status).

**Acceptance.** See the [original criterion](cli.md#req-cli-006-backend-registry) in the active record.

# `REQ-PLG-003`: Canonical handoff

- **Parents:** ["PRD-008"]
- **Design:** "DES-PLG-001"
- **Source:** "docs/specifications/plugin-protocol.md / External Backend Protocol"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-PLG-002](cli.md#req-plg-002-plugin-negotiation-and-canonical-handoff).

**Acceptance.** See the [original criterion](cli.md#req-plg-003-canonical-handoff) in the active record.

# `REQ-CONF-005`: Apply float tolerances

- **Parents:** ["PRD-008"]
- **Design:** "DES-CONF-003"
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Method:** "Conformance"
- **Backend:** "Core"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CONF-004](conformance.md#req-conf-004-conformance-output-comparison).

**Acceptance.** See the [original criterion](conformance.md#req-conf-005-apply-float-tolerances) in the active record.

# `REQ-CONF-006`: Compare flat results

- **Parents:** ["PRD-008"]
- **Design:** "DES-CONF-003"
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Method:** "Conformance"
- **Backend:** "Core"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-CONF-004](conformance.md#req-conf-004-conformance-output-comparison).

**Acceptance.** See the [original criterion](conformance.md#req-conf-006-compare-flat-results) in the active record.

# `REQ-TF-008`: Import Keras and scripted computations

- **Parents:** ["PRD-008"]
- **Design:** "DES-TF-002"
- **Source:** "plugins/tensorflow/README.md"
- **Method:** "Differential"
- **Backend:** "TensorFlow"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-TF-005](conversion.md#req-tf-005-tensorflow-signature-and-model-import).

**Acceptance.** See the [original criterion](conversion.md#req-tf-008-import-keras-and-scripted-computations) in the active record.

# `REQ-TORCH-007`: Preserve PyTorch weight precision

- **Parents:** ["PRD-008"]
- **Design:** "DES-TORCH-002"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Differential"
- **Backend:** "PyTorch"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-TORCH-006](conversion.md#req-torch-006-pytorch-conversion-semantics-and-storage).

**Acceptance.** See the [original criterion](conversion.md#req-torch-007-preserve-pytorch-weight-precision) in the active record.

# `REQ-TORCH-008`: Specialize PyTorch dimensions

- **Parents:** ["PRD-008"]
- **Design:** "DES-TORCH-002"
- **Source:** "plugins/pytorch/README.md"
- **Method:** "Differential"
- **Backend:** "PyTorch"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-TORCH-006](conversion.md#req-torch-006-pytorch-conversion-semantics-and-storage).

**Acceptance.** See the [original criterion](conversion.md#req-torch-008-specialize-pytorch-dimensions) in the active record.

# `REQ-XFW-002`: Convert spatial models both ways

- **Parents:** ["PRD-008"]
- **Design:** "DES-XFW-001"
- **Source:** "docs/specifications/conformance.md / PyTorch and TensorFlow conversion tests"
- **Method:** "Differential"
- **Backend:** "PyTorch and TensorFlow"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-XFW-001](conversion.md#req-xfw-001-bidirectional-framework-conversion).

**Acceptance.** See the [original criterion](conversion.md#req-xfw-002-convert-spatial-models-both-ways) in the active record.

# `REQ-XFW-003`: Convert attention and residual models both ways

- **Parents:** ["PRD-008"]
- **Design:** "DES-XFW-001"
- **Source:** "docs/specifications/conformance.md / PyTorch and TensorFlow conversion tests"
- **Method:** "Differential"
- **Backend:** "PyTorch and TensorFlow"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-XFW-001](conversion.md#req-xfw-001-bidirectional-framework-conversion).

**Acceptance.** See the [original criterion](conversion.md#req-xfw-003-convert-attention-and-residual-models-both-ways) in the active record.

# `REQ-DOT-002`: Quoted labels and repeated operands

- **Parents:** ["PRD-008"]
- **Design:** "DES-DOT-001"
- **Source:** "docs/specifications/cli.md / DOT and VeX visualization"
- **Method:** "Integration"
- **Backend:** "DOT"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-DOT-001](exports.md#req-dot-001-validated-dot-graph-representation).

**Acceptance.** See the [original criterion](exports.md#req-dot-002-quoted-labels-and-repeated-operands) in the active record.

# `REQ-DOT-003`: Validated structural export

- **Parents:** ["PRD-008"]
- **Design:** "DES-DOT-001"
- **Source:** "docs/specifications/cli.md / DOT and VeX visualization"
- **Method:** "Integration"
- **Backend:** "DOT"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-DOT-001](exports.md#req-dot-001-validated-dot-graph-representation).

**Acceptance.** See the [original criterion](exports.md#req-dot-003-validated-structural-export) in the active record.

# `REQ-VEX-002`: Stored inference layers

- **Parents:** ["PRD-003"]
- **Design:** "DES-VEX-001"
- **Source:** "docs/specifications/cli.md / VeX documents"
- **Method:** "Integration"
- **Backend:** "VEX"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-VEX-001](exports.md#req-vex-001-editable-layered-vex-graph-and-metadata).

**Acceptance.** See the [original criterion](exports.md#req-vex-002-stored-inference-layers) in the active record.

# `REQ-VEX-005`: External storage metadata

- **Parents:** ["PRD-003"]
- **Design:** "DES-VEX-001"
- **Source:** "docs/specifications/cli.md / VeX documents"
- **Method:** "Integration"
- **Backend:** "VEX"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-VEX-001](exports.md#req-vex-001-editable-layered-vex-graph-and-metadata).

**Acceptance.** See the [original criterion](exports.md#req-vex-005-external-storage-metadata) in the active record.

# `REQ-GRA-002`: Ordered ports and operands

- **Parents:** ["PRD-001"]
- **Design:** "DES-GRA-001"
- **Source:** "crates/g0-ir/src/graph/builder.rs / input and set_output"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-GRA-001](graph.md#req-gra-001-graph-identity-and-public-ordering).

**Acceptance.** See the [original criterion](graph.md#req-gra-002-ordered-ports-and-operands) in the active record.

# `REQ-TYP-003`: Scalar and empty tensor counts

- **Parents:** ["PRD-001"]
- **Design:** "DES-TYP-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Document"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-TYP-001](graph.md#req-typ-001-tensor-descriptors-and-checked-sizes).

**Acceptance.** See the [original criterion](graph.md#req-typ-003-scalar-and-empty-tensor-counts) in the active record.

# `REQ-VAL-002`: Producer ownership

- **Parents:** ["PRD-001"]
- **Design:** "DES-VAL-001"
- **Source:** "docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-VAL-001](graph.md#req-val-001-valid-acyclic-graph-topology).

**Acceptance.** See the [original criterion](graph.md#req-val-002-producer-ownership) in the active record.

# `REQ-VAL-003`: Acyclic value flow

- **Parents:** ["PRD-001"]
- **Design:** "DES-VAL-001"
- **Source:** "docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-VAL-001](graph.md#req-val-001-valid-acyclic-graph-topology).

**Acceptance.** See the [original criterion](graph.md#req-val-003-acyclic-value-flow) in the active record.

# `REQ-VAL-005`: External descriptor validity

- **Parents:** ["PRD-001"]
- **Design:** "DES-VAL-002"
- **Source:** "docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-VAL-004](graph.md#req-val-004-constant-descriptor-validation).

**Acceptance.** See the [original criterion](graph.md#req-val-005-external-descriptor-validity) in the active record.

# `REQ-JSON-003`: Reject invalid documents

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Conformance fixtures"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-002](json.md#req-json-002-document-parsing-and-validation-stages).

**Acceptance.** See the [original criterion](json.md#req-json-003-reject-invalid-documents) in the active record.

# `REQ-JSON-004`: Keep graph validation separate

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Conformance fixtures"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-002](json.md#req-json-002-document-parsing-and-validation-stages).

**Acceptance.** See the [original criterion](json.md#req-json-004-keep-graph-validation-separate) in the active record.

# `REQ-JSON-007`: Ignore unknown members

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Versions"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-005](json.md#req-json-005-version-compatibility-and-forward-tolerance).

**Acceptance.** See the [original criterion](json.md#req-json-007-ignore-unknown-members) in the active record.

# `REQ-JSON-010`: Independent version axes

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Versions"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-005](json.md#req-json-005-version-compatibility-and-forward-tolerance).

**Acceptance.** See the [original criterion](json.md#req-json-010-independent-version-axes) in the active record.

# `REQ-JSON-011`: Names and Unicode

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Canonical form"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-008](json.md#req-json-008-canonical-state-names-and-numeric-forms).

**Acceptance.** See the [original criterion](json.md#req-json-011-names-and-unicode) in the active record.

# `REQ-JSON-012`: Numeric forms

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Canonical form"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-008](json.md#req-json-008-canonical-state-names-and-numeric-forms).

**Acceptance.** See the [original criterion](json.md#req-json-012-numeric-forms) in the active record.

# `REQ-JSON-013`: Checked template expressions

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-002"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Templates and symbolic dimensions"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-006](json.md#req-json-006-template-specialization-and-bindings).

**Acceptance.** See the [original criterion](json.md#req-json-013-checked-template-expressions) in the active record.

# `REQ-JSON-014`: Command line specialization

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-002"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Templates and symbolic dimensions"
- **Method:** "Conformance"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-JSON-006](json.md#req-json-006-template-specialization-and-bindings).

**Acceptance.** See the [original criterion](json.md#req-json-014-command-line-specialization) in the active record.

# `REQ-MEM-003`: Stable tie breaking

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-001"
- **Source:** "docs/specifications/graph.md / Static memory planning"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-MEM-002](memory.md#req-mem-002-deterministic-compatible-slot-selection).

**Acceptance.** See the [original criterion](memory.md#req-mem-003-stable-tie-breaking) in the active record.

# `REQ-MEM-004`: Dtype isolation

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-001"
- **Source:** "docs/specifications/graph.md / Static memory planning"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-MEM-002](memory.md#req-mem-002-deterministic-compatible-slot-selection).

**Acceptance.** See the [original criterion](memory.md#req-mem-004-dtype-isolation) in the active record.

# `REQ-MEM-006`: Reference widths

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-002"
- **Source:** "docs/specifications/graph.md / Static memory planning"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-MEM-005](memory.md#req-mem-005-reference-payload-budgets).

**Acceptance.** See the [original criterion](memory.md#req-mem-006-reference-widths) in the active record.

# `REQ-MEM-008`: Temporary payload budget

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-002"
- **Source:** "docs/specifications/graph.md / Static memory planning"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-MEM-005](memory.md#req-mem-005-reference-payload-budgets).

**Acceptance.** See the [original criterion](memory.md#req-mem-008-temporary-payload-budget) in the active record.

# `REQ-MEM-009`: Checked budget arithmetic

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-002"
- **Source:** "docs/specifications/graph.md / Static memory planning"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-MEM-007](memory.md#req-mem-007-checked-memory-arithmetic).

**Acceptance.** See the [original criterion](memory.md#req-mem-009-checked-budget-arithmetic) in the active record.

# `REQ-MEM-010`: Prepared tensor identities

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-001"
- **Source:** "crates/g0-ir/src/backends/memory.rs / MemoryPlan"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-MEM-001](memory.md#req-mem-001-prepared-tensor-lifetimes-and-identities).

**Acceptance.** See the [original criterion](memory.md#req-mem-010-prepared-tensor-identities) in the active record.

# `REQ-MEM-011`: Combined feedback payload

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-002"
- **Source:** "crates/g0-ir/src/backends/memory.rs / MemoryPlan"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-MEM-005](memory.md#req-mem-005-reference-payload-budgets).

**Acceptance.** See the [original criterion](memory.md#req-mem-011-combined-feedback-payload) in the active record.

# `REQ-OPS-002`: Constant

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-001"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-001](operations.md#req-ops-001-source-operation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-002-constant) in the active record.

# `REQ-OPS-005`: ReLU

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-005-relu) in the active record.

# `REQ-OPS-006`: Sigmoid

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-006-sigmoid) in the active record.

# `REQ-OPS-007`: Tanh

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-007-tanh) in the active record.

# `REQ-OPS-010`: Transpose

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-010-transpose) in the active record.

# `REQ-OPS-011`: Sub

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-011-sub) in the active record.

# `REQ-OPS-012`: Mul

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-012-mul) in the active record.

# `REQ-OPS-013`: Div

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-013-div) in the active record.

# `REQ-OPS-014`: Neg

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-014-neg) in the active record.

# `REQ-OPS-015`: Exp

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-015-exp) in the active record.

# `REQ-OPS-016`: Sqrt

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-016-sqrt) in the active record.

# `REQ-OPS-017`: GELU

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-017-gelu) in the active record.

# `REQ-OPS-018`: SiLU

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-018-silu) in the active record.

# `REQ-OPS-020`: ReduceSum

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-006"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-019](operations.md#req-ops-019-reduction-and-index-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-020-reducesum) in the active record.

# `REQ-OPS-021`: ReduceMax

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-006"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-019](operations.md#req-ops-019-reduction-and-index-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-021-reducemax) in the active record.

# `REQ-OPS-022`: Concat

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-022-concat) in the active record.

# `REQ-OPS-023`: Gather

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-023-gather) in the active record.

# `REQ-OPS-024`: Slice

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-024-slice) in the active record.

# `REQ-OPS-025`: Expand

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-025-expand) in the active record.

# `REQ-OPS-026`: Squeeze

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-026-squeeze) in the active record.

# `REQ-OPS-027`: Unsqueeze

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-027-unsqueeze) in the active record.

# `REQ-OPS-028`: Pad

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-028-pad) in the active record.

# `REQ-OPS-029`: Where

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-005"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-009](operations.md#req-ops-009-shape-indexing-and-selection-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-029-where) in the active record.

# `REQ-OPS-031`: MaxPool2D

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-007"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-030](operations.md#req-ops-030-spatial-operation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-031-maxpool2d) in the active record.

# `REQ-OPS-032`: AveragePool2D

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-007"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-030](operations.md#req-ops-030-spatial-operation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-032-averagepool2d) in the active record.

# `REQ-OPS-034`: LayerNorm

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-008"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-033](operations.md#req-ops-033-normalization-operation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-034-layernorm) in the active record.

# `REQ-OPS-035`: RMSNorm

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-008"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-033](operations.md#req-ops-033-normalization-operation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-035-rmsnorm) in the active record.

# `REQ-OPS-037`: Less

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-037-less) in the active record.

# `REQ-OPS-038`: LessOrEqual

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-038-lessorequal) in the active record.

# `REQ-OPS-039`: Greater

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-039-greater) in the active record.

# `REQ-OPS-040`: GreaterOrEqual

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-040-greaterorequal) in the active record.

# `REQ-OPS-041`: Not

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-041-not) in the active record.

# `REQ-OPS-042`: And

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-042-and) in the active record.

# `REQ-OPS-043`: Or

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-043-or) in the active record.

# `REQ-OPS-044`: Cast

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-044-cast) in the active record.

# `REQ-OPS-045`: Range

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-009"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-036](operations.md#req-ops-036-comparison-logical-conversion-and-range-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-045-range) in the active record.

# `REQ-OPS-046`: Erf

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-046-erf) in the active record.

# `REQ-OPS-047`: Log

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 3"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-047-log) in the active record.

# `REQ-OPS-048`: MaskedSoftmax

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-004"
- **Source:** "docs/specifications/operations.md / Opset 4"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-008](operations.md#req-ops-008-softmax-and-masked-normalization-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-048-maskedsoftmax) in the active record.

# `REQ-OPS-049`: Abs

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-049-abs) in the active record.

# `REQ-OPS-050`: Sin

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-050-sin) in the active record.

# `REQ-OPS-051`: Cos

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-051-cos) in the active record.

# `REQ-OPS-052`: Pow

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-052-pow) in the active record.

# `REQ-OPS-053`: Min

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-053-min) in the active record.

# `REQ-OPS-054`: Max

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-054-max) in the active record.

# `REQ-OPS-055`: Clip

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-002"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-003](operations.md#req-ops-003-elementwise-arithmetic-and-activation-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-055-clip) in the active record.

# `REQ-OPS-056`: ReduceMin

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-006"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-019](operations.md#req-ops-019-reduction-and-index-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-056-reducemin) in the active record.

# `REQ-OPS-057`: ArgMax

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-006"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-019](operations.md#req-ops-019-reduction-and-index-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-057-argmax) in the active record.

# `REQ-OPS-058`: Batched matrix multiplication

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-003"
- **Source:** "docs/specifications/operations.md / Opset 1"
- **Method:** "Conformance"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-004](operations.md#req-ops-004-matrix-product-contracts).

**Acceptance.** See the [original criterion](operations.md#req-ops-058-batched-matrix-multiplication) in the active record.

# `REQ-OPS-060`: Partition convolution channels

- **Parents:** ["PRD-002"]
- **Design:** "DES-OPS-007"
- **Source:** "docs/specifications/operations.md / Opset 2"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPS-059](operations.md#req-ops-059-spatial-validation-boundaries).

**Acceptance.** See the [original criterion](operations.md#req-ops-060-partition-convolution-channels) in the active record.

# `REQ-OPT-003`: Options and counts

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-001"
- **Source:** "crates/g0-ir/src/optimizer/mod.rs / OptimizationOptions and OptimizationReport"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPT-001](optimization.md#req-opt-001-validated-non-mutating-rebuild-and-pass-reporting).

**Acceptance.** See the [original criterion](optimization.md#req-opt-003-options-and-counts) in the active record.

# `REQ-OPT-010`: Delayed feedback after compaction

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-004"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Differential"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPT-009](optimization.md#req-opt-009-observable-equivalence-across-rewrites).

**Acceptance.** See the [original criterion](optimization.md#req-opt-010-delayed-feedback-after-compaction) in the active record.

# `REQ-OPT-011`: External weight identity

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-004"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Differential"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPT-009](optimization.md#req-opt-009-observable-equivalence-across-rewrites).

**Acceptance.** See the [original criterion](optimization.md#req-opt-011-external-weight-identity) in the active record.

# `REQ-OPT-012`: Constant folding at numerical limits

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-004"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Differential"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-OPT-009](optimization.md#req-opt-009-observable-equivalence-across-rewrites).

**Acceptance.** See the [original criterion](optimization.md#req-opt-012-constant-folding-at-numerical-limits) in the active record.

# `PRD-007`: Preserve weight integrity

- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [PRD-003](product.md#prd-003-exchange-reproducible-graphs-and-weights).

# `PRD-008`: Provide interoperable extension points

- **Source:** "docs/specifications/plugin-protocol.md and plugins/README.md"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [PRD-005](product.md#prd-005-interoperable-and-compatible-extension-points).

# `REQ-NUM-002`: Binary16 conversion boundaries

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-002"
- **Source:** "crates/g0-ir/src/halfprec.rs / conversions"
- **Method:** "Unit"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-NUM-001](reference.md#req-num-001-half-precision-representation-and-rounding).

**Acceptance.** See the [original criterion](reference.md#req-num-002-binary16-conversion-boundaries) in the active record.

# `REQ-NUM-003`: Bfloat16 conversion coverage

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-002"
- **Source:** "crates/g0-ir/src/halfprec.rs / conversions"
- **Method:** "Unit"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-NUM-001](reference.md#req-num-001-half-precision-representation-and-rounding).

**Acceptance.** See the [original criterion](reference.md#req-num-003-bfloat16-conversion-coverage) in the active record.

# `REQ-NUM-012`: Ignore NaN in extrema reductions

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-005"
- **Source:** "docs/specifications/operations.md / Opset 5"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-NUM-011](reference.md#req-num-011-reduction-boundary-semantics).

**Acceptance.** See the [original criterion](reference.md#req-num-012-ignore-nan-in-extrema-reductions) in the active record.

# `REQ-NUM-017`: Float32 convolution rounding

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-006"
- **Source:** "docs/specifications/graph.md / Matrix products and convolution"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-NUM-015](reference.md#req-num-015-float32-matrix-and-convolution-accumulation).

**Acceptance.** See the [original criterion](reference.md#req-num-017-float32-convolution-rounding) in the active record.

# `REQ-NUM-018`: Convolution bias order

- **Parents:** ["PRD-002"]
- **Design:** "DES-NUM-006"
- **Source:** "docs/specifications/graph.md / Matrix products and convolution"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-NUM-015](reference.md#req-num-015-float32-matrix-and-convolution-accumulation).

**Acceptance.** See the [original criterion](reference.md#req-num-018-convolution-bias-order) in the active record.

# `REQ-EXE-002`: Preserve typed inputs and convert convenience inputs

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-001"
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-EXE-001](reference.md#req-exe-001-input-binding-and-validation).

**Acceptance.** See the [original criterion](reference.md#req-exe-002-preserve-typed-inputs-and-convert-convenience-inputs) in the active record.

# `REQ-EXE-003`: Reject invalid input bindings

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-001"
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-EXE-001](reference.md#req-exe-001-input-binding-and-validation).

**Acceptance.** See the [original criterion](reference.md#req-exe-003-reject-invalid-input-bindings) in the active record.

# `REQ-EXE-005`: Keep branches and repeated results live

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-002"
- **Source:** "docs/specifications/graph.md / Observable Values"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-EXE-004](reference.md#req-exe-004-output-signature-and-liveness).

**Acceptance.** See the [original criterion](reference.md#req-exe-005-keep-branches-and-repeated-results-live) in the active record.

# `REQ-EXE-007`: Resolve external data on execution

- **Parents:** ["PRD-002"]
- **Design:** "DES-EXE-003"
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-EXE-006](reference.md#req-exe-006-execution-profile-and-weight-resolution).

**Acceptance.** See the [original criterion](reference.md#req-exe-007-resolve-external-data-on-execution) in the active record.

# `REQ-RUST-005`: Private matrix packing

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-003"
- **Source:** "crates/g0-ir/src/emitters/rust/planning.rs / packed_matrices"
- **Method:** "Differential"
- **Backend:** "Rust"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-RUST-004](rust.md#req-rust-004-standalone-kernel-selection-and-specialization).

**Acceptance.** See the [original criterion](rust.md#req-rust-005-private-matrix-packing) in the active record.

# `REQ-RUST-007`: Double precision

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-003"
- **Source:** "crates/g0-ir/src/backends/rust.rs / RustBackend"
- **Method:** "Differential"
- **Backend:** "Rust"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-RUST-006](rust.md#req-rust-006-typed-and-double-precision-results).

**Acceptance.** See the [original criterion](rust.md#req-rust-007-double-precision) in the active record.

# `REQ-STA-004`: Compatible and unique positions

- **Parents:** ["PRD-001"]
- **Design:** "DES-STA-001"
- **Source:** "docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-STA-001](state.md#req-sta-001-recurrent-pair-validity).

**Acceptance.** See the [original criterion](state.md#req-sta-004-compatible-and-unique-positions) in the active record.

# `REQ-STA-007`: Independent typed histories

- **Parents:** ["PRD-002"]
- **Design:** "DES-STA-002"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Recurrent state"
- **Method:** "Reference"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-STA-002](state.md#req-sta-002-delayed-and-independent-typed-histories).

**Acceptance.** See the [original criterion](state.md#req-sta-007-independent-typed-histories) in the active record.

# `REQ-STA-008`: Replacing the next input

- **Parents:** ["PRD-002"]
- **Design:** "DES-STA-002"
- **Source:** "crates/g0-ir/src/runtime/state.rs / ExecutorState::set"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-STA-005](state.md#req-sta-005-transactional-state-updates-and-retry).

**Acceptance.** See the [original criterion](state.md#req-sta-008-replacing-the-next-input) in the active record.

# `REQ-WGT-003`: Package bounds

- **Parents:** ["PRD-007"]
- **Design:** "DES-WGT-001"
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-WGT-002](weights.md#req-wgt-002-weight-package-structure-and-bounds).

**Acceptance.** See the [original criterion](weights.md#req-wgt-003-package-bounds) in the active record.

# `REQ-WGT-007`: Entry consistency

- **Parents:** ["PRD-007"]
- **Design:** "DES-WGT-001"
- **Source:** "crates/g0-ir/src/weights.rs / WeightPackageBuilder"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-WGT-002](weights.md#req-wgt-002-weight-package-structure-and-bounds).

**Acceptance.** See the [original criterion](weights.md#req-wgt-007-entry-consistency) in the active record.

# `REQ-QNT-002`: Scale selection

- **Parents:** ["PRD-007"]
- **Design:** "DES-QNT-001"
- **Source:** "crates/g0-ir/src/validation/structure.rs / validate_linear_quantization"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-QNT-001](weights.md#req-qnt-001-quantization-descriptors-and-parameters).

**Acceptance.** See the [original criterion](weights.md#req-qnt-002-scale-selection) in the active record.

# `REQ-QNT-003`: Zero point bounds

- **Parents:** ["PRD-007"]
- **Design:** "DES-QNT-001"
- **Source:** "crates/g0-ir/src/validation/structure.rs / validate_linear_quantization"
- **Method:** "Integration"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-QNT-001](weights.md#req-qnt-001-quantization-descriptors-and-parameters).

**Acceptance.** See the [original criterion](weights.md#req-qnt-003-zero-point-bounds) in the active record.

# `REQ-QNT-006`: Logical half precision

- **Parents:** ["PRD-007"]
- **Design:** "DES-QNT-002"
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Method:** "Reference"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [REQ-QNT-005](weights.md#req-qnt-005-quantized-and-half-precision-decoding).

**Acceptance.** See the [original criterion](weights.md#req-qnt-006-logical-half-precision) in the active record.
