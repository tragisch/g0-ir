+++
product_id: "G0-IR",
+++

# Planned complementary roadmap requirements

These work packages extend the [dynamic computation plan](../plans/dynamic-computation.md#abdeckung-der-bestehenden-roadmap). P2 is high priority for applicable dynamic algorithms; P3 is medium priority and P4 is demand-driven. Each work package requires its own scope approval; R2 is required for variable-width beam search acceptance.

# `REQ-ROAD-001`: Specify complex tensor semantics

- **Parents:** ["PRD-001"]
- **Design:** "DES-ROAD-001"
- **Source:** "docs/plans/dynamic-computation.md / R1; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Conformance"
- **Backend:** "Core and capable backends"
- **Planned:** true

**Priority.** P4.

Complex numbers have explicit versioned logical types, layouts, operations and wire contracts.

**Acceptance.** Round-trip typed complex tensors and weights deterministically; reject invalid layouts, payload sizes and dtype/operation combinations. Compare the selected complex arithmetic subset with an independent numerical oracle and check backend capabilities.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-002`: Specify sparse tensor semantics

- **Parents:** ["PRD-001"]
- **Design:** "DES-ROAD-001"
- **Source:** "docs/plans/dynamic-computation.md / R1; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Conformance"
- **Backend:** "Core and capable backends"
- **Planned:** true

**Priority.** P4.

An independently versioned sparse tensor profile defines representation, index and duplicate semantics.

**Acceptance.** Round-trip each supported sparse format, including an empty tensor. Reject out-of-range indices, inconsistent descriptors and malformed offsets. Test duplicate indices according to the declared rule and compare supported sparse operations with independent dense results.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-003`: Specify structured value profiles

- **Parents:** ["PRD-001"]
- **Design:** "DES-ROAD-001"
- **Source:** "docs/plans/dynamic-computation.md / R1; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Conformance"
- **Backend:** "Core and capable backends"
- **Planned:** true

**Priority.** P4.

Structured values such as tables and strings use independently scoped types, layouts and operation contracts.

**Acceptance.** For each approved profile, round-trip representative typed values including empty values and Unicode strings where supported. Reject malformed shapes, encodings and records. Compare supported operations with an independent structured-value reference; demonstrate profile rejection in unsupported backends.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-004`: Provide cumulative sum

- **Parents:** ["PRD-002"]
- **Design:** "DES-ROAD-002"
- **Source:** "docs/plans/dynamic-computation.md / R2; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"
- **Planned:** true

**Priority.** P2.

Versioned CumSum defines axis, supported dtypes and inclusive/exclusive semantics.

**Acceptance.** Compare positive and negative axes, empty axes, singleton and multi-element tensors, and inclusive/exclusive modes against an independent cumulative sum; reject invalid axes or dtypes and verify capability advertisement.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-005`: Provide runtime-variable top-k selection

- **Parents:** ["PRD-002"]
- **Design:** "DES-ROAD-002"
- **Source:** "docs/plans/dynamic-computation.md / R2; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Reference"
- **Backend:** "Reference and Rust"
- **Planned:** true

**Priority.** P2.

Versioned TopK returns corresponding typed values and indices with a defined axis and deterministic tie rule, supporting runtime k.

**Acceptance.** Check k=0, 1, axis length and out-of-range k, positive and negative axes, ties and varying shapes. Compare values, indices and ordering with an independent stable selection. Demonstrate variable-width beam search in a structured program and require capability diagnostics where unsupported.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-006`: Provide FFT and inverse FFT

- **Parents:** ["PRD-002"]
- **Design:** "DES-ROAD-003"
- **Source:** "docs/plans/dynamic-computation.md / R3; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Reference"
- **Backend:** "Reference and capable backends"
- **Planned:** true

**Priority.** P3.

FFT/IFFT define complex input/output layout, axes, lengths and normalization; depends on the complex tensor profile.

**Acceptance.** Compare impulse, sinusoid and non-power-of-two lengths with an independent DFT or FFT reference. Check forward and inverse roundtrip, documented normalization, invalid axes and lengths, typed results and backend capability.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-007`: Execute native quantized arithmetic

- **Parents:** ["PRD-002"]
- **Design:** "DES-ROAD-004"
- **Source:** "docs/plans/dynamic-computation.md / R4; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Differential"
- **Backend:** "Reference, Rust and capable plugin backends"
- **Planned:** true

**Priority.** P3.

Native low-bit kernels define integer accumulation, scales, zero points, rounding and quantized activation representations.

**Acceptance.** Compare packed weight and activation kernels with an independent integer oracle at representative and boundary values. Check out-of-range inputs, rounding, saturation or overflow rules and output dtype. Preserve existing dequantization behavior and test per-backend capability and actual runtime execution. Record paired memory and latency benchmarks versus prior dequantization plus numerical error against the declared tolerance.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-008`: Define streaming and real-time contracts

- **Parents:** ["PRD-006"]
- **Design:** "DES-ROAD-005"
- **Source:** "docs/plans/dynamic-computation.md / R5; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Reference"
- **Backend:** "Reference and capable streaming backends"
- **Planned:** true

**Priority.** P3.

A streaming profile defines sample/frame rates, block sizes, time base, bounded buffering, overflow behavior and a platform-specific latency contract.

**Acceptance.** Compare a continuous signal with multiple permitted block partitions and independent reference. Check reset, underflow, overflow, ordering and bounded buffer usage. Measure latency against the declared budget on named hardware and scheduler, with inputs and measurement conditions recorded. Depends on structured state execution.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-ROAD-009`: Define a GPU compute resource profile

- **Parents:** ["PRD-005"]
- **Design:** "DES-ROAD-006"
- **Source:** "docs/plans/dynamic-computation.md / R6; docs/guides/scope.md / Current limits and roadmap"
- **Method:** "Differential"
- **Backend:** "Capable GPU backend"
- **Planned:** true

**Priority.** P4.

A separate GPU compute profile versions resource bindings, buffer/texture types, dispatch, time uniforms, access and synchronization.

**Acceptance.** Execute a deterministic reference compute kernel or scene on native GPU hardware and compare readback with an independent reference at declared tolerance. Exercise texture and buffer binding, time uniforms, access/synchronization and reject missing or incompatible resources. Record backend profile and runtime evidence.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.
