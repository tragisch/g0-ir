+++
product_id: "G0-IR",
+++

# Proposed runtime preparation boundary

# `DES-PREP-001`: Separate concrete preparation from session cache policy

- **Manual Verification:** true
- **Source:** "docs/release-0.6.md / Delivery B"

[RuntimeSession](../../crates/g0-ir/src/runtime/dynamic.rs) currently stores
shape keys and ReferenceExecutor instances. Keep this concrete representation
for the [PREP contracts](../requirements/preparation.md).

1. Validate invocation inputs before touching the cache. Use all ordered
   input shapes as the key within the owning session.
2. On a hit, reuse the prepared executor. On a miss, a private preparation
   function specializes RuntimeGraph and constructs ReferenceExecutor using
   the existing model order, lifetimes and resolver. It cannot mutate the cache.
3. Count successful preparations once. Preserve current output conversion,
   reinsertion after execution, and least-recently-used eviction above eight
   entries. Binding and construction errors precede cache mutation. A kernel
   error after preparation follows the existing execution path.

Review the helper boundary and static call paths. Reject a design that adds
dynamic dispatch to static execution or exposes a public device API without
a second implementation. A future plugin owns its device resources. The
current file conversion protocol does not guarantee their lifetime across
processes.
