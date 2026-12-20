+++
product_id: "G0-IR",
+++

# JSON design

# `DES-JSON-001`: Separate decoding, validation and canonical writing

- **Manual Verification:** true
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Document rules"

**Decision.** [The codec](../../crates/g0-ir/src/serialization/json.rs) parses JSON, checks supported versions, interprets records and verifies references and opset restrictions. [Structural validation](../../crates/g0-ir/src/validation/structure.rs) runs separately so inspection tools can diagnose graphs that decode but cannot execute.

**Invariant.** Read only recognized fields and preserve declared metadata. Write the current layout from graph records in a fixed order with sorted map keys and distinguish integral floats from integers. The schema describes vocabulary and shape. Cross-record integrity requires reader checks.

**Canonical order.** State pairs refer to input and output positions. Keeping `state` immediately after `outputs` groups the port declarations and preserves the existing v4 fixture bytes. The reader looks up members by name, so it also accepts `state` after `nodes`.

**Review.** Compare each failure stage and the valid corpus with the [JSON requirements](../requirements/json.md). Check writer order against the [document table](../../crates/g0-ir/spec/g0-ir-json.md#document) and round-trip a document with reordered members.

# `DES-JSON-002`: Specialize before constructing a graph

- **Manual Verification:** true
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Templates and symbolic dimensions"

**Decision.** [The reader](../../crates/g0-ir/src/serialization/json.rs) validates the declaration and supplied bindings, evaluates dimension expressions in supported positions, removes the declaration and passes the concrete document to the normal decoder. This keeps graph validation and execution independent of symbolic arithmetic.

**Invariant.** Every symbol must be declared and bound. Multiplication has precedence over addition and subtraction. A negative signed data value may be valid even when the same result would be an invalid shape.

**Review.** Check expressions across shapes, attributes and inline data. Round-trip the result without a dimension environment and verify that incomplete bindings cannot produce a graph.
