+++
product_id: "G0-IR",
+++

# Backend capabilities

# `DES-CAP-001`: Profile decoding

- **Manual Verification:** true
- **Source:** "crates/g0-ir/spec/capabilities.schema.json"

Decode profile v1 independently of the graph format. Convert names to enums, check the promotion subset and apply historical defaults only to absent fields. Preserve operation restrictions through serialization.

# `DES-CAP-002`: Prepared graph and backend-specific checks

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/backends/capabilities.rs / Capabilities and docs/specifications/plugin-protocol.md / Backends"
- **Replaces:** ["DES-CAP-003"]

## DES-CAP-002: Prepared graph checks

Validate the original graph and optionally optimize it. Check the resulting ports, values and nodes in deterministic order before scheduling. Attribute lists constrain present attributes. Named rules inspect input roles, axes, bias, padding or result rank.

## DES-CAP-003: Backend specific restrictions

A profile is a necessary filter. Emitters can restrict operations by operand role. Promotion describes computation precision separately from the tensor dtype. Profile and source checks do not exercise a device runtime.
