+++
product_id: "G0-IR",
+++

# Static memory planning

# `REQ-MEM-001`: Prepared tensor lifetimes and identities

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-001"
- **Source:** "docs/specifications/graph.md / Static memory planning and crates/g0-ir/src/backends/memory.rs / MemoryPlan"
- **Method:** "Integration"
- **Replaces:** ["REQ-MEM-010"]

## REQ-MEM-001: Disjoint lifetimes

Temporary slot reuse must respect inclusive execution positions. A returned tensor remains live through the position following execution so later operations cannot overwrite it.

**Acceptance.** On a branching graph with a returned intermediate and a repeated operand, check that tensors sharing a slot have strictly disjoint lifetimes, the returned intermediate survives and reuse reduces the budget.

## REQ-MEM-010: Prepared tensor identities

The plan indexes allocations by IDs after optimization. Removed nodes consume no slots.

**Acceptance.** Return an identity and require a borrowed 24-byte input with no slots. Return the other branch and check its new ID, inclusive output lifetime and single 24-byte slot.

# `REQ-MEM-002`: Deterministic compatible slot selection

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-001"
- **Source:** "docs/specifications/graph.md / Static memory planning"
- **Method:** "Integration"
- **Replaces:** ["REQ-MEM-003", "REQ-MEM-004"]

## REQ-MEM-002: Smallest sufficient capacity

Choose the smallest free slot of the right dtype that can hold the tensor. This leaves larger buffers available for later work.

**Acceptance.** Offer several free capacities, including one too small. Assert the exact chosen slot and capacity.

## REQ-MEM-003: Stable tie breaking

For equally suitable slots choose the lowest slot ID to make plans reproducible.

**Acceptance.** Release two slots of the same dtype and capacity in reverse ID order. Assert reuse of the lower ID.

## REQ-MEM-004: Dtype isolation

Only reuse a slot with the same dtype to preserve its representation contract.

**Acceptance.** Offer a free slot of equal byte capacity with a different dtype and check that the planner declines it.

# `REQ-MEM-005`: Reference payload budgets

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-002"
- **Source:** "docs/specifications/graph.md / Static memory planning and crates/g0-ir/src/backends/memory.rs / MemoryPlan"
- **Method:** "Integration"
- **Replaces:** ["REQ-MEM-006", "REQ-MEM-008", "REQ-MEM-011"]

## REQ-MEM-005: Persistent payloads

Account for decoded constant bytes and all k tensors of every delay line, including the next input. This separates persistent data from working space.

**Acceptance.** Check that a four-element float32 constant and a depth-three state of that shape require 16 constant bytes and 48 state bytes.

## REQ-MEM-006: Reference widths

Use reference storage widths for promoted data so a deployment estimate includes widening.

**Acceptance.** Check eight bytes per int32 element and four bytes per float16 and bfloat16 element.

## REQ-MEM-008: Temporary payload budget

Inputs are borrowed and constants persist. Both must have no temporary slot. Each temporary slot contributes its capacity once.

**Acceptance.** Check absent slots for the input and constant and exact equality of temporary bytes and summed slot capacities.

## REQ-MEM-011: Combined feedback payload

Sum each pair at its own reference width and delay depth separately from borrowed inputs.

**Acceptance.** Require 28 state bytes for three int64 scalars and two pairs of booleans. Constants and temporary slots cost zero in this input-only plan. Exclude allocator overhead, scratch and output copies.

# `REQ-MEM-007`: Checked memory arithmetic

- **Parents:** ["PRD-006"]
- **Design:** "DES-MEM-002"
- **Source:** "docs/specifications/graph.md / Static memory planning"
- **Method:** "Integration"
- **Replaces:** ["REQ-MEM-009"]

## REQ-MEM-007: Checked tensor size

Reject a tensor whose byte count cannot be represented safely to avoid reporting a wrapped size.

**Acceptance.** Preparing an int32 input shaped [usize::MAX, 2] must return an overflow error.

## REQ-MEM-009: Checked budget arithmetic

Overflow while scaling a delay line or adding payloads must fail preparation even if each individual tensor fits.

**Acceptance.** Exceed the budget with a large depth and independently with sums of representable payloads. Expect an error without allocating payload buffers.
