+++
product_id: "G0-IR",
+++

# Graph visualization

# `REQ-DOT-001`: Validated DOT graph representation

- **Parents:** ["PRD-005"]
- **Design:** "DES-DOT-001"
- **Source:** "docs/specifications/cli.md / DOT and VeX visualization"
- **Method:** "Integration"
- **Backend:** "DOT"
- **Replaces:** ["REQ-DOT-002", "REQ-DOT-003"]

## REQ-DOT-001: Graph and output identity

Use a legal graph identifier and stable node and output IDs.

**Acceptance.** Check a leading digit, space and reserved word, left-to-right orientation and the producer link to the marked output.

## REQ-DOT-002: Quoted labels and repeated operands

Keep names and tensor descriptions readable for repeated inputs.

**Acceptance.** Check the escaped backslash, newline and quote in a node name and exactly two typed edges for x + x.

## REQ-DOT-003: Validated structural export

The DOT command validates structure independently of external data.

**Acceptance.** Remove the weight package, check the typed weight edge and absence of the package name, then reject a dimension mismatch.

# `REQ-VEX-001`: Editable layered VeX graph and metadata

- **Parents:** ["PRD-003"]
- **Design:** "DES-VEX-001"
- **Source:** "docs/specifications/cli.md / VeX documents"
- **Method:** "Integration"
- **Backend:** "VEX"
- **Replaces:** ["REQ-VEX-002", "REQ-VEX-005"]

## REQ-VEX-001: Editable graph and input ports

Preserve graph identity, parallel connections and tensor metadata.

**Acceptance.** Check escaped Unicode graph and node labels, both indexed ports of x + x, their tensor identity and a separate output terminal.

## REQ-VEX-002: Stored inference layers

Provide an initial layout with producers above consumers.

**Acceptance.** Decode the input, sum and output records in ID order at successive heights 352, 200 and 48 with three edges.

## REQ-VEX-005: External storage metadata

Export a standalone view without loading weights.

**Acceptance.** Remove the package and check both external storage descriptors, linear category and output shape. The package path must be absent.

# `REQ-VEX-003`: Version two document bytes

- **Parents:** ["PRD-003"]
- **Design:** "DES-VEX-002"
- **Source:** "https://github.com/tragisch/vex-format/tree/v0.1.0"
- **Method:** "Golden"
- **Backend:** "VEX"

Use a little-endian v2 header, UTF-8 DOT, native layout and binary property list.

**Acceptance.** Check the magic, version, reserved bytes, byte count and state offset. Compare a nonempty layout byte for byte with the native writer fixture.

# `REQ-VEX-004`: Validate before writing

- **Parents:** ["PRD-005"]
- **Design:** "DES-VEX-001"
- **Source:** "docs/specifications/cli.md / VeX documents"
- **Method:** "Integration"
- **Backend:** "VEX"

Require an output file and preserve it on validation failure.

**Acceptance.** Compare CLI output with library bytes, reject a missing destination and confirm an invalid product leaves the previous file intact.

# `REQ-VEX-006`: Reject invalid network data

- **Parents:** ["PRD-003"]
- **Design:** "DES-VEX-002"
- **Source:** "https://github.com/tragisch/vex-format/tree/v0.1.0"
- **Method:** "Integration"
- **Backend:** "VEX"

Reject malformed network input before returning a document.

**Acceptance.** Reject a NUL in text, a missing endpoint and a nonfinite coordinate.
