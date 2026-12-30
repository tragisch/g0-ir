+++
product_id: "G0-IR",
+++

# Runtime plan preparation

Backend preparation is verified on main. The
[verification record](../verification/backend-preparation.md) documents acceptance.
The [runtime contract](../specifications/runtime-shapes.md) remains authoritative.

# `REQ-PREP-001`: Preserve concrete execution across preparation

- **Parents:** ["PRD-002"]
- **Design:** "DES-PREP-001"
- **Source:** "docs/specifications/runtime-shapes.md"
- **Method:** "Differential"
- **Backend:** "Reference"

Prepare a concrete executor only after valid input binding. Reuse the model's schedule, lifetimes and configured weight resolver.

**Acceptance.** For the imported attention model run two valid bindings A and B followed by A again. Compare every ordered output, dtype, shape and value with independent concrete execution using existing tolerances. Include an external weight case with a supplied resolver. Inspect schedule and lifetime reuse and verify that the final call performs no specialization or executor construction.

The implementation uses a private preparation function and the existing model schedule, lifetimes and resolver. See the [verification record](../verification/backend-preparation.md).

# `REQ-PREP-002`: Retain bounded least-recently-used plans

- **Parents:** ["PRD-006"]
- **Design:** "DES-PREP-001"
- **Source:** "docs/specifications/runtime-shapes.md"
- **Method:** "Integration"
- **Backend:** "Reference"

Keep successful preparation count independent of the number of retained plans. Bindings use all input shapes in port order and are local to the session.

**Acceptance.** Start empty. Prepare eight distinct valid bindings A through H, touch A, then prepare I. The session reports eight cached plans and nine preparations. Repeating A keeps those counts. Repeating B raises preparations to ten with eight retained. Change only a non-first input shape in an independent valid case and require a distinct plan. A second session starts empty. Retain the 1,000-call bound check.

The runtime cache tests cover eviction order, complete keys and session isolation.

# `REQ-PREP-003`: Recover from rejected bindings and preparation failures

- **Parents:** ["PRD-002"]
- **Design:** "DES-PREP-001"
- **Source:** "docs/specifications/runtime-shapes.md"
- **Method:** "Integration"
- **Backend:** "Reference"

A failed binding or preparation must leave successful plans usable and must permit a corrected retry.

**Acceptance.** With a full cache, reject a conflicting symbol and a shape that fails specialization. Exercise a failing preparation using a controlled test fixture. Verify diagnostics, unchanged preparation and occupancy counts, and unchanged eviction order on the next successful miss. Retry a valid binding and compare outputs with a fresh session. Test execution errors after successful preparation separately.

Preparation and execution error tests distinguish failed construction from a successfully prepared plan whose execution fails.
