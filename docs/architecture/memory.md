+++
product_id: "G0-IR",
+++

# Static memory design

# `DES-MEM-001`: Schedule temporary slots by last use

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Static memory planning"

**Decision.** [The planner](../../crates/g0-ir/src/backends/memory.rs) first records inclusive production and read positions on the prepared graph. Count each operand use, including repeated operands. Mark every graph output live through the end sentinel. This keeps early outputs available even after their last internal consumer.

**Invariant.** At position p only slots released strictly before p are free. The ordered set uses (dtype, capacity, slot ID). The first entry in the same dtype range with capacity at least the requested size implements best fit and stable ties. If the range is empty, append a new slot.

**Review.** Compare the [allocation requirements](../requirements/memory.md) against overlapping intervals, competing capacities, equal capacities and mixed dtypes. Disjoint intervals alone cannot establish the choice among free slots.

# `DES-MEM-002`: Count reference payloads separately

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Static memory planning"

**Decision.** Compute tensor bytes from the checked shape product and the width of the reference representation. Half values occupy four bytes and int32 values eight. Reject tensor sizes above the addressable limit. Use checked multiplication and addition for depth and accumulated budgets.

**Invariant.** Inputs are borrowed. Count decoded constants once, count each temporary slot when created and charge each state pair its input size times its depth. Reuse adds no capacity.

**Review.** Reconcile each sum against [the plan](../../crates/g0-ir/src/backends/memory.rs) on the prepared graph. These estimates exclude allocator overhead, scratch buffers and output copies. They provide no bound on process memory or promise of arena allocation.
