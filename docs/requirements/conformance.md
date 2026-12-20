+++
product_id: "G0-IR",
+++

# Conformance corpus

# `REQ-CONF-001`: Read corpus tensors

- **Parents:** ["PRD-005"]
- **Design:** "DES-CONF-001"
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Method:** "Conformance"
- **Backend:** "Core"

Fixture data must agree with graph ports.

**Acceptance.** Read the committed corpus and reproduce its bytes. Reject wrong names, types, equal-size shape changes and short payloads.

# `REQ-CONF-002`: Classify each graph

- **Parents:** ["PRD-005"]
- **Design:** "DES-CONF-002"
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Method:** "Conformance"
- **Backend:** "Core"

Each graph must receive one ordered verdict or a conformance error.

**Acceptance.** Distinguish acceptance, profile rejection and emission rejection. Propagate both validation and optimization failures as invalid rejections.

# `REQ-CONF-003`: Pin the execution set

- **Parents:** ["PRD-005"]
- **Design:** "DES-CONF-002"
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Method:** "Conformance"
- **Backend:** "Rust"

Backend acceptance must select the cases actually exercised.

**Acceptance.** For Rust reject only the two half precision cases and execute each remaining graph in both optimization modes.

# `REQ-CONF-004`: Conformance output comparison

- **Parents:** ["PRD-005"]
- **Design:** "DES-CONF-003"
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Method:** "Conformance"
- **Backend:** "Core"
- **Replaces:** ["REQ-CONF-005", "REQ-CONF-006"]

## REQ-CONF-004: Compare typed outputs

Preserve output order, count, shape, type and exact discrete values.

**Acceptance.** Reject swapped or missing outputs, reshaping, type substitution, a changed boolean and adjacent large integers even with relative tolerance.

## REQ-CONF-005: Apply float tolerances

Finite error may reach atol + rtol × abs(expected). Match NaNs by class and infinities by sign.

**Acceptance.** Accept the exact combined boundary. Reject excess error, invalid tolerance, a finite replacement for NaN and a sign change for infinity.

## REQ-CONF-006: Compare flat results

The legacy float32 path must check all concatenated outputs.

**Acceptance.** Compare every reference result at its absolute tolerance and reject both a changed element and a shortened result.

# `REQ-CONF-007`: Cover the operation registry and opsets

- **Parents:** ["PRD-005"]
- **Design:** "DES-CONF-001"
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Method:** "Conformance"
- **Backend:** "Core"

The shared backend corpus must contain every registered operation and every supported opset.

**Acceptance.** Read the committed graphs before optimization. Require an empty difference against both the operation registry and the known opset versions. Check required and optional attributes on the nodes.
