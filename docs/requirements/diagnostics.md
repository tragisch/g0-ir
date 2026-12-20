+++
product_id: "G0-IR",
+++

# Validation and error contracts

# `REQ-VAL-007`: Shape errors retain context

- **Parents:** ["PRD-001"]
- **Design:** "DES-VAL-003"
- **Source:** "docs/requirements/error-inventory.md / Error inventory"
- **Method:** "Integration"

Shape failures must preserve the operands and the construction stage.

**Acceptance.** Invalid MatMul, Reshape and Transpose leave the graph unchanged and identify the conflicting shapes or permutation. An edited Add reports both shapes and the node name. Executor construction retains that validation error.

# `REQ-VAL-008`: Structure precedes executable checks

- **Parents:** ["PRD-002"]
- **Design:** "DES-VAL-003"
- **Source:** "docs/requirements/error-inventory.md / Error inventory"
- **Method:** "Integration"

The executable profile requires at least one output and checks types after structure.

**Acceptance.** Accept two float32 outputs. Distinguish no output, float16, legacy quantization, inline quantized data and float64 linear quantization by error variant and offending value where applicable.

# `REQ-VAL-009`: Weight failure stages

- **Parents:** ["PRD-003"]
- **Design:** "DES-VAL-004"
- **Source:** "docs/requirements/error-inventory.md / Error inventory"
- **Method:** "Integration"

Weight failures must identify the stage and preserve the relevant entry, value or I/O cause.

**Acceptance.** Distinguish a bad entry length, corrupt package and failed write. A missing package passes structural validation and fails resolver validation. A short payload identifies the external value during emission.

# `REQ-VAL-010`: Corpus diagnostics

- **Parents:** ["PRD-005"]
- **Design:** "DES-VAL-004"
- **Source:** "docs/requirements/error-inventory.md / Error inventory"
- **Method:** "Conformance"

Corpus errors must distinguish fixture access, decoding, case validation and comparison.

**Acceptance.** Report the path for a missing graph or malformed manifest, reject inconsistent input metadata as a corpus error and locate a wrong result by output and element.
