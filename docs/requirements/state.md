+++
product_id: "G0-IR",
+++

# Recurrent state

# `REQ-STA-001`: Recurrent pair validity

- **Parents:** ["PRD-001"]
- **Design:** "DES-STA-001"
- **Source:** "docs/specifications/graph.md / Data Model and docs/specifications/graph.md / Structural Validation"
- **Method:** "Integration"
- **Replaces:** ["REQ-STA-004"]

## REQ-STA-001: Positive state depth

Each pair needs at least one stored step to avoid a dependency within the same invocation. The default depth is one.

**Acceptance.** Build default and depth-three pairs. Reject zero in the builder without appending a pair and reject a manually corrupted graph during validation.

## REQ-STA-004: Compatible and unique positions

Pair positions index the ordered graph inputs and outputs. A position can belong to only one pair. Both endpoints must exist and agree in shape and dtype so that feedback is well typed.

**Acceptance.** Reject duplicate inputs, duplicate outputs, missing positions on either side, mismatched shapes and equal-shaped mismatched dtypes.

# `REQ-STA-002`: Delayed and independent typed histories

- **Parents:** ["PRD-002"]
- **Design:** "DES-STA-002"
- **Source:** "docs/specifications/graph.md / Data Model and crates/g0-ir/spec/g0-ir-json.md / Recurrent state"
- **Method:** "Reference"
- **Backend:** "Reference"
- **Replaces:** ["REQ-STA-007"]

## REQ-STA-002: Delayed feedback

A pair of depth k supplies zeros for steps 1 through k and the paired output of step t − k thereafter. Optimization must preserve this history.

**Acceptance.** Compare six float32 steps and the final ordered history against an independent recurrence for depths one, two and three on original and optimized graphs.

## REQ-STA-007: Independent typed histories

A delay line belongs to one pair even when input order, output order and declaration order differ.

**Acceptance.** Round-trip crossed int64 and bool pairs of depths three and two. Check typed zeros, six step outputs and the final current and pending values in logical order.

# `REQ-STA-003`: Generated Rust agrees with the executor

- **Parents:** ["PRD-002"]
- **Design:** "DES-STA-003"
- **Source:** "docs/specifications/graph.md / Data Model"
- **Method:** "Differential"
- **Backend:** "Reference and Rust"

A standalone stateful runner must preserve the observable step outputs and the history needed to resume execution.

**Acceptance.** Compile and run the emitted depth-three float32 cell. Compare the bits of every output over six steps and all final state tensors in logical order with the executor.

# `REQ-STA-005`: Transactional state updates and retry

- **Parents:** ["PRD-002"]
- **Design:** "DES-STA-002"
- **Source:** "crates/g0-ir/src/runtime/executor.rs / ReferenceExecutor::execute_step and crates/g0-ir/src/runtime/state.rs / ExecutorState::set"
- **Method:** "Integration"
- **Backend:** "Reference"
- **Replaces:** ["REQ-STA-008"]

## REQ-STA-005: Failure preserves state

A caller must be able to retry a step after an input error without advancing its state.

**Acceptance.** Supply a wrong input count, wrong tensor length and state from a different depth. Check the errors and compare state with its pre-call snapshot.

## REQ-STA-008: Replacing the next input

Replacing one current tensor returns the previous value. Validation is deferred until the next step.

**Acceptance.** Check a missing pair and a wrong replacement type after warm-up. Compare the entire state after failure, restore the tensor and retry without advancing either history twice.

# `REQ-STA-006`: State on the wire

- **Parents:** ["PRD-003"]
- **Design:** "DES-STA-001"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Recurrent state"
- **Method:** "Integration"

Readers must distinguish port positions from value IDs. Writers omit empty state and depth one for compatibility. Omitted depth means one.

**Acceptance.** Round-trip a pair with default and explicit depth three. Normalize explicit one, omit empty state and reject zero, negative, fractional and string depths.

# `REQ-STA-009`: Generated mixed delays

- **Parents:** ["PRD-002"]
- **Design:** "DES-STA-003"
- **Source:** "crates/g0-ir/spec/g0-ir-json.md / Recurrent state"
- **Method:** "Golden"
- **Backend:** "Rust"

A compiled step must route each feedback tensor to its own typed delay line.

**Acceptance.** Compile a two-pair graph and compare six ordered output pairs with the depth-three integer and depth-two boolean sequences.
