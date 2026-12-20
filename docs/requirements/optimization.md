+++
product_id: "G0-IR",
+++

# Graph optimization

# `REQ-OPT-001`: Validated non-mutating rebuild and pass reporting

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-001"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff and crates/g0-ir/src/optimizer/mod.rs / OptimizationOptions and OptimizationReport"
- **Method:** "Integration"
- **Replaces:** ["REQ-OPT-003"]

## REQ-OPT-001: Validation and ownership

Optimization must preserve the input and propagate validation errors.

**Acceptance.** Compare the original with its snapshot and a second optimized graph with the first. Require the exact validation error for a dangling output.

## REQ-OPT-003: Options and counts

Options isolate rewrites and the report distinguishes transformations from net removals.

**Acceptance.** Disable all passes, enable elimination and folding individually and check a seven-to-five node rebuild with one merged reshape.

# `REQ-OPT-002`: Live ports and state

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-001"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Integration"

Remove unreachable computation while retaining the public signature.

**Acceptance.** Remove a dead activation, retain an unused input and check three distinct ordered outputs and the depth-two state pair after compaction. Compare delayed steps before and after optimization.

# `REQ-OPT-004`: Shape identities and chains

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-002"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Integration"

Eliminate identity views and compose consecutive reshapes and transposes without dropping genuine permutations.

**Acceptance.** Remove an identity pair, count merged reshapes, retain one composed transpose and compare execution.

# `REQ-OPT-005`: Batch broadcasting

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-002"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Reference"

Only bypass Expand when MatMul will produce the same batch shape.

**Acceptance.** Expand a weight to two batches. Require elimination for a two-batch input and retention for a singleton batch. Check both row products.

# `REQ-OPT-006`: Finite constant folding

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-002"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Integration"

Fold eligible inline operations while preserving runtime work for external, non-finite and size-increasing cases.

**Acceptance.** Compare executed results, count constant replacements and retain division by zero, an unresolved operand and growing views.

# `REQ-OPT-007`: Layout propagation

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-002"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Integration"

Reduce copies on compatible paths without changing results.

**Acceptance.** Count slices and transposes, compare unfactorable and row-wise cases, disable propagation and require zero rewrites on a second pass over the packed projection.

# `REQ-OPT-008`: Explicit mask fusion

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-002"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Integration"

Only the opt-in pass may introduce MaskedSoftmax for a matching attention pattern.

**Acceptance.** Keep the default pattern, count one enabled opset-four fusion, compare fully and partly masked rows and reject a near match.

# `REQ-OPT-009`: Observable equivalence across rewrites

- **Parents:** ["PRD-004"]
- **Design:** "DES-OPT-004"
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Method:** "Differential"
- **Replaces:** ["REQ-OPT-010", "REQ-OPT-011", "REQ-OPT-012"]

## REQ-OPT-009: Typed output equivalence

Rebuilding, conservative optimization and opt-in fusion must preserve output order, shapes, types and values.

**Acceptance.** Execute every corpus graph as supplied and under each option set. Compare the ordered output descriptors and typed values exactly.

## REQ-OPT-010: Delayed feedback after compaction

Removing dead nodes and merging reshapes must preserve observable results and delayed state.

**Acceptance.** Compare step results and the entire depth-two state after each of six calls with changing inputs, including ring wraparound.

## REQ-OPT-011: External weight identity

Rewrites must preserve package references and resolved results.

**Acceptance.** Remove an identity reshape above an external linear layer. Compare both descriptors and check both executions against the scalar weighted sum with bias.

## REQ-OPT-012: Constant folding at numerical limits

Folding must preserve wrapping arithmetic, signed zero, subnormal doubles and nonfinite division.

**Acceptance.** Require two folded nodes. Check the wrapped int32 sum, negative zero sign, smallest negative subnormal, NaN and positive infinity at their original output positions including a duplicate.
