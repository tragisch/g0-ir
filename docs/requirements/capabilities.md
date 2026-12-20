+++
product_id: "G0-IR",
+++

# Backend capabilities

# `REQ-CAP-001`: Capability profile interchange and validation

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-001"
- **Source:** "crates/g0-ir/spec/capabilities.schema.json and crates/g0-ir/src/backends/capabilities.rs / Capabilities"
- **Method:** "Integration"
- **Replaces:** ["REQ-CAP-002", "REQ-CAP-003"]

## REQ-CAP-001: Profile interchange

Profiles must retain capabilities and identify the intended backend.

**Acceptance.** Round-trip the built-in and a restricted custom profile. Check schema vocabulary and rule names and reject a different backend name.

## REQ-CAP-002: Legacy defaults

Omitted keys must keep the original v1 meaning.

**Acceptance.** Read formats and opsets 1 through 4, multiple outputs, no promotion and the pre-float64 external set. Ignore an unknown member. Rewrite and re-read the legacy profile, accept opsets 1–4 and reject opset 5 on a valid input-only graph.

## REQ-CAP-003: Invalid declarations

Reject unknown names and invalid restrictions before use.

**Acceptance.** Reject profile v2, nonpositive and overflowing versions, unknown operations, dtypes and rules, promotion outside the dtype list and missing allowed values.

# `REQ-CAP-004`: Capability eligibility and diagnostics

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-002"
- **Source:** "crates/g0-ir/src/backends/capabilities.rs / Capabilities"
- **Method:** "Integration"
- **Replaces:** ["REQ-CAP-005", "REQ-CAP-006", "REQ-CAP-007"]

## REQ-CAP-004: Capability diagnostics

Validate first, then check opset and output count before value and operation support.

**Acceptance.** Distinguish validation, version, output count, dtype and missing MatMul errors. Include the backend and node in the operation diagnostic.

## REQ-CAP-005: Constant and storage policy

Quantization, required payloads and external storage have independent controls.

**Acceptance.** Toggle each permission and reject a float32 reference when only float16 storage is enabled.

## REQ-CAP-006: Convolution limits

Allowed attributes, bias and padding rules constrain valid convolutions.

**Acceptance.** Accept unit dilation and symmetric pads. Reject dilation two, asymmetric pads on either axis and missing mandatory bias with the corresponding reason.

## REQ-CAP-007: Shape and operand rules

Named restrictions apply to actual axes, ranks and operand types.

**Acceptance.** Test final and non-final softmax axes, matrix versus vector reshape and Add with three floating types versus int64.

# `REQ-CAP-008`: Preparation and emission

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-002"
- **Source:** "docs/specifications/plugin-protocol.md / Backends"
- **Method:** "Integration"

The profile must admit the prepared graph for successful built-in emission.

**Acceptance.** Check emitted corpus cases against the profile and prepare them. Reject live Neg and unoptimized constant Neg but accept its folded form.

# `REQ-CAP-009`: Core AI operand roles

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-002"
- **Source:** "plugins/coreai/README.md"
- **Method:** "Integration"
- **Backend:** "Core AI"

Logical support depends on the role of a value.

**Acceptance.** Check emitted half and bfloat16 types, accept integer Gather indices and reject integer Concat even when the profile accepts it.

# `REQ-CAP-010`: Declared promotion

- **Parents:** ["PRD-005"]
- **Design:** "DES-CAP-002"
- **Source:** "plugins/nm_lib/src/nm_lib.profile.json"
- **Method:** "Integration"
- **Backend:** "nm_lib"

Expose the computation width separately from accepted logical types.

**Acceptance.** Require nm_lib to list and promote both half types, leave float32 unpromoted and exclude float64. Compare emitted JSON with the prepared graph.
