+++
product_id: "G0-IR",
+++

# Graph visualization

# `DES-DOT-001`: DOT identifiers and labels

- **Manual Verification:** true
- **Source:** "docs/specifications/cli.md / DOT and VeX visualization"

Use storage indices for identities and sanitize the graph identifier separately from quoted labels. Emit one edge per operand and mark produced outputs with double circles.

# `DES-VEX-001`: Layered inference view

- **Manual Verification:** true
- **Source:** "docs/specifications/cli.md / VeX documents"

Keep node indices, number input ports and append output terminals. Assign layers by distance from sinks. Describe tensors and storage from the validated graph alone.

# `DES-VEX-002`: VeX network encoding

- **Manual Verification:** true
- **Source:** "https://github.com/tragisch/vex-format/tree/v0.1.0"

Write the editable DOT and binary layout from the same ordered nodes and edges. Store the absolute state offset after encoding the layout. Validate text, geometry and endpoints before returning bytes.
