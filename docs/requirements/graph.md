+++
product_id: "G0-IR",
+++

# Graph construction and validation

# `REQ-GRA-001`: Graph identity and public ordering

- **Parents:** ["PRD-001"]
- **Design:** "DES-GRA-001"
- **Source:** "docs/specifications/graph.md / Data Model and crates/g0-ir/src/graph/builder.rs / input and set_output"
- **Method:** "Integration"
- **Replaces:** ["REQ-GRA-002"]

## REQ-GRA-001: Stable node and value identity

IDs identify positions independently of display names.

**Acceptance.** Build two inputs and an addition. Check all three IDs, names, single outputs and reverse producer links.

## REQ-GRA-002: Ordered ports and operands

Port order defines the public signature.

**Acceptance.** Reverse the operands, register an output twice and require first registration order. Preserve an explicitly repeated position across validation and JSON.

# `REQ-GRA-003`: Reject unknown values atomically

- **Parents:** ["PRD-001"]
- **Design:** "DES-GRA-001"
- **Source:** "crates/g0-ir/src/graph/builder.rs / tensor and operation"
- **Method:** "Integration"

Failed lookup must leave the graph reusable.

**Acceptance.** Reject an unknown tensor, graph output and second operand of a newer operation. Compare the whole graph including its version with the snapshot.

# `REQ-TYP-001`: Tensor descriptors and checked sizes

- **Parents:** ["PRD-001"]
- **Design:** "DES-TYP-001"
- **Source:** "docs/specifications/graph.md / Data Model and crates/g0-ir/spec/g0-ir-json.md / Document"
- **Method:** "Integration"
- **Replaces:** ["REQ-TYP-003"]

## REQ-TYP-001: Tensor descriptors and typed annotations

Layout and names supplement shape and dtype. Metadata and extension attributes remain distinct.

**Acceptance.** Round-trip a named NC tensor, graph and node metadata and all six attribute variants. Compare the complete graph.

## REQ-TYP-003: Scalar and empty tensor counts

A scalar occupies one element and a zero extent empties a tensor.

**Acceptance.** Accept 1, 0 and 6 float32 elements for [], [2,0,3] and [2,3]. Reject one extra element without mutation. Reject overflowing element counts, storage sizes and unrepresentable strides before validation or execution can multiply them.

# `REQ-TYP-002`: Nine logical type names

- **Parents:** ["PRD-001"]
- **Design:** "DES-TYP-001"
- **Source:** "docs/specifications/graph.md / Data Model"
- **Method:** "Conformance"

Canonical names are case-sensitive.

**Acceptance.** Check every declared spelling in both directions and reject Float32.

# `REQ-VAL-001`: Valid acyclic graph topology

- **Parents:** ["PRD-001"]
- **Design:** "DES-VAL-001"
- **Source:** "docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"
- **Replaces:** ["REQ-VAL-002", "REQ-VAL-003"]

## REQ-VAL-001: Graph and node references

Edited graphs must be safe to traverse.

**Acceptance.** Corrupt input and output ports, node edges and both positional record IDs separately. Require the offending field or node and ID.

## REQ-VAL-002: Producer ownership

A declared output belongs to the node that produces it.

**Acceptance.** Reject absent, incorrect and out-of-range producer IDs with the affected value.

## REQ-VAL-003: Acyclic value flow

Repeated operands are legal dependencies.

**Acceptance.** Order a chain using a duplicated operand and reject a self-edge and a two-node cycle.

# `REQ-VAL-004`: Constant descriptor validation

- **Parents:** ["PRD-001"]
- **Design:** "DES-VAL-002"
- **Source:** "docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"
- **Replaces:** ["REQ-VAL-005"]

## REQ-VAL-004: Inline constant validity

Inline data must fit its declared constant.

**Acceptance.** Accept the int32 upper endpoint. Reject overflow, a bool mismatch, wrong length, float32 NaN, float64 infinity and data on an input.

## REQ-VAL-005: External descriptor validity

Structural checks must work without the package.

**Acceptance.** Accept a coherent descriptor for an absent file and reject an empty path, wrong element count, wrong byte count and incompatible storage separately.

# `REQ-VAL-006`: Version and arity diagnostics

- **Parents:** ["PRD-001"]
- **Design:** "DES-VAL-001"
- **Source:** "docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"

The active opset limits allowed signatures.

**Acceptance.** Reject opsets 0 and 6, Neg under opset 1 and missing input or output under opset 2. Check the version, node or count carried by each error.
