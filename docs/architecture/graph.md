+++
product_id: "G0-IR",
+++

# Graph construction and validation

# `DES-GRA-001`: Append one named result

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/graph/builder.rs / Graph::operation"

Resolve every operand before changing the version or appending records. Allocate node and value IDs from their respective vector lengths. Input registration preserves insertion order. Output registration checks membership, while an edited output vector may contain repeated positions.

# `DES-TYP-001`: Separate logical descriptors and physical payloads

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Data Model"

Keep the tensor shape, name and layout alongside its dtype. Use the product of static dimensions for inline storage. The empty product is one. Typed extension attributes and string metadata travel separately from tensor payloads.

# `DES-VAL-001`: Check indices before traversal

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/validation/structure.rs / topological_order"

Check graph ports and record IDs before using them as indices. Validate ownership on node outputs and follow producer links on inputs. Count every edge, including repeated uses. Drain zero-indegree nodes and reject any remainder before validating signatures in dependency order.

# `DES-VAL-002`: Validate constants before resolving packages

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/validation/structure.rs / validate_constant"

Check the value owner, its logical type and the matching inline variant or external descriptor. Reject non-finite float payloads and integers outside the declared width. Keep file access in the explicit resolver path.
