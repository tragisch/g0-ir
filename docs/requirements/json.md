+++
product_id: "G0-IR",
+++

# G0-IR JSON

# `REQ-JSON-001`: Canonical fixture round trip

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Conformance fixtures"
- **Method:** "Golden"

Canonical documents must survive reading, validation and writing unchanged so producers can compare results byte for byte.

**Acceptance.** For every valid fixture, validate the parsed graph and reproduce every byte including the fixture newline supplied by the harness. Preserve integral float attributes as floats.

# `REQ-JSON-002`: Document parsing and validation stages

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Conformance fixtures"
- **Method:** "Conformance"
- **Replaces:** ["REQ-JSON-003", "REQ-JSON-004"]

## REQ-JSON-002: Reject malformed JSON

Distinguish a broken JSON stream from a well-formed document that violates the interchange contract.

**Acceptance.** Return a parse error for each invalid/parse fixture, including truncation, trailing comma, NaN, a second document and repeated object member names (including equivalent escaped names).

## REQ-JSON-003: Reject invalid documents

The reader must enforce the document rules before handing out a graph so clients can rely on record identity and references.

**Acceptance.** All invalid/schema fixtures must pass syntax checking and fail reading. Include discontinuous IDs, dangling references, unavailable operations, unknown names and unsupported versions.

## REQ-JSON-004: Keep graph validation separate

Inspection tools must be able to read a well-formed document whose graph is structurally invalid.

**Acceptance.** Read every invalid/validation fixture successfully and reject each graph during structural validation.

# `REQ-JSON-005`: Version compatibility and forward tolerance

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Versions"
- **Method:** "Conformance"
- **Replaces:** ["REQ-JSON-007", "REQ-JSON-010"]

## REQ-JSON-005: Read earlier layouts

Formats one through three remain readable and writers upgrade them to format four without silently accepting future layouts.

**Acceptance.** Read a representative document per historical layout, compare its graph and assert v4 output. Reject a future version.

## REQ-JSON-007: Ignore unknown members

Readers must allow additional object members for forward compatibility and canonical writers must drop them while retaining metadata.

**Acceptance.** Add unknown root and nested members to a valid graph. Compare the parsed graph and rewritten bytes with the original.

## REQ-JSON-010: Independent version axes

Format selects the wire layout and opset selects operation availability.

**Acceptance.** Read representative formats 1 through 4 at each opset 1 through 5, upgrade to v4 and compare graphs. Reject opset 6, swapped data or quantization layouts and unknown kinds. Revalidate and execute every corpus graph at each later opset and compare typed outputs and recurrent steps.

# `REQ-JSON-006`: Template specialization and bindings

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-002"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Templates and symbolic dimensions"
- **Method:** "Conformance"
- **Replaces:** ["REQ-JSON-013", "REQ-JSON-014"]

## REQ-JSON-006: Specialize templates

A template must resolve declared symbols to concrete values before graph processing. This keeps symbolic dimensions out of normal execution.

**Acceptance.** Bind shapes, integer-array attributes and int64 data, check multiplication precedence and re-read concrete output. Reject malformed or duplicate names, missing or stray bindings, undeclared symbols and negative shapes.

## REQ-JSON-013: Checked template expressions

Only format four supports templates. Operators separate operands and evaluation uses checked signed arithmetic.

**Acceptance.** Reject templates in versions one to three, juxtaposed numbers, negative shapes and overflowing literals, products, sums and differences. Allow signed inline results and whitespace around operators.

## REQ-JSON-014: Command line specialization

CLI bindings must produce the same concrete graph as the library.

**Acceptance.** Compare canonical JSON for N equal to four. Reject missing, undeclared, duplicate and negative CLI bindings.

# `REQ-JSON-008`: Canonical state, names and numeric forms

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Canonical form and Document and crates/g0-ir/spec/g0-ir-json.md / Canonical form"
- **Method:** "Conformance"
- **Replaces:** ["REQ-JSON-011", "REQ-JSON-012"]

## REQ-JSON-008: Canonical state position

Canonical writers place non-empty state between outputs and values and omit empty state. Readers accept any object member order so other producers can supply equivalent documents.

**Acceptance.** Compare the order of root keys against the normative document table with and without state. Move state after nodes in the input and require the same graph and canonical output bytes.

## REQ-JSON-011: Names and Unicode

Keep optional node, value and tensor names distinct. Escape controls and sort metadata by Unicode code point.

**Acceptance.** Round-trip null and distinct non-ASCII names. Check quote, backslash, whitespace and control escapes, graph and node key order across the BMP boundary, valid surrogate pairs and broken halves.

## REQ-JSON-012: Numeric forms

Fractions and exponents distinguish floats from integers. A mixed numeric array becomes a float array.

**Acceptance.** Compare sorted attribute bytes and a second write for scalar and array forms. Reject integer overflow, non-finite float64 conversion and values overflowing float32 in legacy and current payloads.

# `REQ-JSON-009`: Schema vocabulary

- **Parents:** ["PRD-003"]
- **Design:** "DES-JSON-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.schema.json"
- **Method:** "Conformance"

The published schema must track the operations, dtypes and format version exposed by the implementation so other tools recognize the same vocabulary.

**Acceptance.** Compare operation and dtype names including counts and check the current format version in the schema.
