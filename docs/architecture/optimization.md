+++
product_id: "G0-IR",
+++

# Graph optimization

# `DES-OPT-001`: Validated rebuild

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"

Validate before traversal. Map live values to contiguous IDs in topological order, retaining every input and output position. State pairs refer to positions. Accumulate pass counts across layout rounds and compute net removals from the final graph.

# `DES-OPT-002`: Local and layout rewrite patterns

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Replaces:** ["DES-OPT-003"]

## DES-OPT-002: Local rewrites

Compose permutations and bypass compatible shape operations. Compare the broadcast result before bypassing a batch expansion. Evaluate eligible inline nodes with the reference kernels and keep only finite results.

## DES-OPT-003: Layout and mask patterns

Reduce copies per consumer by factoring view chains or moving them across row-wise operations. Rebuild after rewrites for at most eight rounds. Recognize the attention mask separately because fusion can raise the opset.

# `DES-OPT-004`: Preserve execution across rewrites

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"

Use the same inputs and resolver before and after each rebuild. Compare the ordered tensor descriptors and typed results directly, without flattening or converting to float32. Keep state slots indexed by public ports as node IDs change. Preserve external references until execution. Check folded constants at the declared precision and leave nonfinite results for runtime evaluation.
