+++
product_id: "G0-IR",
+++

# ONNX interchange design

These records describe the [ONNX profile](../../plugins/onnx/README.md). Static, runtime-shape and forward Scan conversion use the optional plugin contract.

The plugin uses the official Python `onnx` package to read, write, check and
infer shapes. In an evaluation of seven small models, the Rust parsers
`rten-onnx` 0.28 and `onnx-rs` 0.1.3 lost information: graph names, or the
difference between an unknown and a fixed zero dimension. ONNX Runtime serves
as an independent reference in tests only. A model that the profile cannot
represent is rejected with a diagnostic; the plugin never writes a silently
changed approximation.

# `DES-ONNX-001`: Isolate ONNX interchange in an optional plugin

- **Manual Verification:** true
- **Source:** "docs/requirements/onnx-interchange.md / REQ-ONNX-001, REQ-ONNX-002"

Use the official ONNX Python package for model parsing, writing, checking and available shape inference. Implement semantic conversion in optional frontend and backend plugins. Define binary output, external data, capability diagnostics and versioned protocol changes before implementation. Keep ONNX Runtime as a test oracle and preserve `REQ-DYN-001` through `REQ-DYN-004`.

# `DES-ONNX-002`: Convert the declared static subset in both directions

- **Manual Verification:** true
- **Source:** "docs/requirements/onnx-interchange.md / REQ-ONNX-003, REQ-ONNX-004, REQ-ONNX-005"

Map ONNX domain/opset and operator variants to explicit G0-IR contracts; use only semantics-preserving decompositions. Preserve observable ports and weights, reject unsupported combinations, and compare each direction independently with ONNX Runtime and the reference executor. Roundtrips supplement independent comparisons.

# `DES-ONNX-003`: Preserve dynamic shape meaning

- **Manual Verification:** true
- **Source:** "docs/requirements/onnx-interchange.md / REQ-ONNX-006, REQ-ONNX-007"

After dynamic P1, represent fixed, named and unknown dimensions distinctly. Map supported runtime shape computations and constraints explicitly; specialize only on request and reject relationships that cannot be represented faithfully. An ONNX dimension name is not an arithmetic expression.

The [runtime-shape contract](../specifications/runtime-shapes.md) defines version 1. The ONNX plugin maps opaque names to internal symbols, retains original spelling and lowers dimension-derived integer shape vectors to ONNX Shape/Gather/Concat and arithmetic. Public constraints without an equivalent ONNX representation are rejected.

# `DES-ONNX-004`: Map control flow to typed regions

- **Manual Verification:** true
- **Source:** "docs/requirements/onnx-interchange.md / REQ-ONNX-008, REQ-ONNX-009, REQ-ONNX-010"

The approved forward Scan RNN is covered by REQ-ONNX-008. Additional structured regions and zero-length ONNX Runtime parity retain their separate planned contracts REQ-ONNX-009 and REQ-ONNX-010.

After dynamic P2 and for an identified model, map supported ONNX subgraphs, captures, branches, loop state and scan outputs to explicit typed regions. Reject unsupported captures or region contracts. StatePair alone does not represent an ONNX loop.

The approved first target is a custom RNN encoded as one forward Scan. Its [runtime version 2 contract](../specifications/scan-program.md) defines explicit carry, one sequence input, one sequence output and a prepared concrete body.
