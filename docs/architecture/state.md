+++
product_id: "G0-IR",
+++

# Recurrent state design

# `DES-STA-001`: Keep recurrence outside the DAG

- **Manual Verification:** true
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Recurrent state"

**Decision.** A state pair stores positions into the ordered input and output lists. A back edge would make the graph cyclic. Keeping the association at the boundary also lets a stateless consumer call the ordinary graph function.

**Invariant.** The builder rejects depth zero before insertion. The JSON reader checks position bounds and depth representation. An absent depth becomes one. The writer elides this default. Graph validation rechecks bounds, depth, uniqueness and matching dtype and shape for graphs built or edited in memory.

**Review.** Compare [the builder](../../crates/g0-ir/src/graph/builder.rs), [wire codec](../../crates/g0-ir/src/serialization/json.rs) and [state validator](../../crates/g0-ir/src/validation/state.rs) against the [state requirements](../requirements/state.md). Separate position errors from well-formed documents containing incompatible tensors.

# `DES-STA-002`: Commit feedback after a successful step

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor::execute_step"

**Decision.** Each pair has a next input and a ring of k − 1 later outputs, initially zero. Bind the next input by position and execute the graph before updating any pair. At depth one replace the next input directly. Otherwise move the oldest pending tensor into that input, put the new output into the vacated slot and advance the cursor.

**Invariant.** Before step t, the next input is the output from t − k or zero during warm-up. A rejected call leaves the previous history available for retry. State outputs stay internal to the step interface.

**Review.** Trace wraparound in [the executor](../../crates/g0-ir/src/runtime/executor.rs) against an independent sequence, including the final pending order. Check invalid inputs before any state update. The pilot exercises a float32 cell and makes no all-dtype equivalence claim. The [Delay Three sweep](../../benchmarks/RESULTS.md#delay-three) measures runtime state overhead; the acceptance criteria concern feedback, observable values and history.

# `DES-STA-003`: Emit a standalone step wrapper

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Data Model"

**Decision.** [The Rust emitter](../../crates/g0-ir/src/emitters/rust/state.rs) generates a zero-initialized state type and a step wrapper around the ordinary run function. This keeps generated models independent of the G0-IR runtime. The wrapper emits extra ring storage and a cursor only for depth greater than one.

**Invariant.** The wrapper feeds and returns ports in graph order and exposes the same logical history as the executor. Physical ring order can differ from chronological order.

**Review.** Compile the emitted source and compare output and history bits in chronological order. Source inspection alone cannot detect an incorrect cursor update.
