+++
product_id: "G0-IR",
+++

# Runtime plan preparation

Backend P0 is a proposed follow-up to the ONNX candidate. The
[0.6 plan](../release-0.6.md) defines the release decision.
The [runtime contract](../specifications/runtime-shapes.md) remains authoritative.

# `REQ-PREP-001`: Preserve concrete execution across preparation

- **Parents:** ["PRD-002"]
- **Design:** "DES-PREP-001"
- **Source:** "docs/release-0.6.md / Delivery B / 1 and 2"
- **Method:** "Differential"
- **Backend:** "Reference"
- **Planned:** true

Prepare a concrete executor only after valid input binding. Reuse the model's schedule, lifetimes and configured weight resolver.

**Acceptance.** For the imported attention model run two valid bindings A and B followed by A again. Compare every ordered output, dtype, shape and value with independent concrete execution using existing tolerances. Include an external weight case with a supplied resolver. Inspect schedule and lifetime reuse and verify that the final call performs no specialization or executor construction.

**Open.** Record the paired baseline, preparation observations and named differential tests for the extraction.

# `REQ-PREP-002`: Retain bounded least-recently-used plans

- **Parents:** ["PRD-006"]
- **Design:** "DES-PREP-001"
- **Source:** "docs/release-0.6.md / Delivery B / 1"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Planned:** true

Keep successful preparation count independent of the number of retained plans. Bindings use all input shapes in port order and are local to the session.

**Acceptance.** Start empty. Prepare eight distinct valid bindings A through H, touch A, then prepare I. The session reports eight cached plans and nine preparations. Repeating A keeps those counts. Repeating B raises preparations to ten with eight retained. Change only a non-first input shape in an independent valid case and require a distinct plan. A second session starts empty. Retain the 1,000-call bound check.

**Open.** Add named checks for eviction order, complete keys and session isolation.

# `REQ-PREP-003`: Recover from rejected bindings and preparation failures

- **Parents:** ["PRD-002"]
- **Design:** "DES-PREP-001"
- **Source:** "docs/release-0.6.md / Delivery B / 1 and 3"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Planned:** true

A failed binding or preparation must leave successful plans usable and must permit a corrected retry.

**Acceptance.** With a full cache, reject a conflicting symbol and a shape that fails specialization. Exercise a failing preparation using a controlled test fixture. Verify diagnostics, unchanged preparation and occupancy counts, and unchanged eviction order on the next successful miss. Retry a valid binding and compare outputs with a fresh session. Test execution errors after successful preparation separately.

**Open.** Supply failure and recovery tests and record the distinction between preparation and execution errors.
