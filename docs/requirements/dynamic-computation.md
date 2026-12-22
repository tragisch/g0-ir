+++
product_id: "G0-IR",
+++

# Planned dynamic computation

Priorities P0–P4 and dependency gates are defined in the [expansion plan](../plans/dynamic-computation.md#freigabereihenfolge-und-aufwand). P0 applies to every implemented extension. P4 requires a separate scope decision. Runtime-shape P1 and the first forward Scan region of P2 are implemented. Static protection gates have corresponding conformance and comparative performance evidence; further extensions remain planned.

# `REQ-DYN-001`: Preserve the static graph API and interchange

- **Parents:** ["PRD-001"]
- **Design:** "DES-DYN-001"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-001"
- **Method:** "Conformance"
- **Backend:** "Core"

**Priority.** P0.

Existing static graph clients and serialized documents retain their contracts.

**Acceptance.** Compile the existing Rust examples without modification. Read all previously supported JSON versions and compare canonical v4 output bytes for the static corpus. Compare ordered ports, tensor descriptors, state pairs and results against the starting revision. Reject both self-edges and multi-node cycles.

The static baseline snapshot and existing JSON, cycle and conformance tests pass.

**Open.** Mantra records supplementary evidence for the snapshot; the complete static build and corpus checks are documented in the stage report.

# `REQ-DYN-002`: Retain the prepared static execution path

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-001"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-002"
- **Method:** "Integration"
- **Backend:** "Reference and Rust"

**Priority.** P0.

Static execution continues to reuse its prepared dependency schedule and lifetimes without runtime shape binding, graph reconstruction, program dispatch or gradient tape management.

**Acceptance.** Inspect the cached schedule and lifetimes across repeated execute and execute_step calls and compare their order and storage with preparation. Instrument the static path and require zero shape-binding, graph-rebuilding, region-dispatch and tape events. Repeat with standalone generated Rust.

The prepared schedule and lifetimes are reused across repeated static calls; the instrumented test observes zero runtime-shape binding or graph specialization events. Standalone generated Rust passes the corpus and benchmark probes.

**Open.** Mantra records these as supplementary evidence; region dispatch and gradient tapes remain future capabilities.

# `REQ-DYN-003`: Preserve static allocation and resource estimates

- **Parents:** ["PRD-006"]
- **Design:** "DES-DYN-001"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-003"
- **Method:** "Differential"
- **Backend:** "Reference and Rust"

**Priority.** P0.

The statically determined memory plan and warm execution allocation behavior remain stable.

**Acceptance.** For the existing static conformance corpus compare slot IDs, capacities, inclusive lifetimes and constant, state and temporary payload budgets with the starting revision. With identical inputs and backend configurations compare per-call heap allocation counts of warm Reference and generated Rust execution. Require no additional allocations.

The [paired platform measurements](../../benchmarks/results/dynamic-p0/README.md) show equal allocation counts and bytes in all rounds. Static memory plans match the snapshot.

**Open.** The benchmark reports are manual evidence; Mantra does not yet collect them as acceptance tests.

# `REQ-DYN-004`: Preserve static backend and optimization contracts

- **Parents:** ["PRD-005"]
- **Design:** "DES-DYN-001"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-004"
- **Method:** "Conformance"
- **Backend:** "Core and existing backends"

**Priority.** P0.

The existing static capability, optimization, runtime and dependency contracts remain compatible.

**Acceptance.** Compare each existing profile acceptance and rejection result. Run optimized and unoptimized corpus graphs and compiled standalone Rust against their existing numerical oracles and tolerances. Exercise existing plugin protocols without new mandatory fields. Inspect the core Cargo dependency graph and require zero third-party Rust dependencies.

Static optimized/unoptimized execution, plugin contracts and backend tests pass, and Cargo dependencies are unchanged.

**Open.** The full compatibility suite and dependency inspection are manual evidence in addition to the snapshot linked to this requirement.

# `REQ-DYN-005`: Bind symbolic tensor dimensions at execution time

- **Parents:** ["PRD-001"]
- **Design:** "DES-DYN-002"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-005"
- **Method:** "Differential"
- **Backend:** "Reference"

**Priority.** P1.

A fixed-rank model can use symbolic dimensions and supported dimension expressions throughout its signature until an invocation binds them.

**Acceptance.** Load one serialized [B,S,H] model once and run (B,S)=(1,3),(4,7),(2,1),(1,3). Compare typed results and output shapes with independently specialized static graphs. Test repeated symbols, B*5, declared bounds, zero extents, overflow and conflicting input bindings with tensor/dimension diagnostics. Existing load-time templates still bind as before.

The [runtime-shape contract](../specifications/runtime-shapes.md) and named runtime tests are implemented. The comparative P0 platform measurements are recorded in the [stage report](../../benchmarks/results/dynamic-p0/README.md).

# `REQ-DYN-006`: Infer and plan concrete runtime tensor shapes

- **Parents:** ["PRD-006"]
- **Design:** "DES-DYN-002"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-006"
- **Method:** "Integration"
- **Backend:** "Reference"

**Priority.** P1.

Runtime shape inference provides concrete dimensions and checked payload sizes before dispatching supported kernels. Compatible prepared plans may be reused with bounded retention.

**Acceptance.** Exercise MatMul, broadcast, Reshape, Transpose, Concat, Gather, Slice, reduction and Softmax in dynamic graphs. Compare shapes and values with equivalent concrete graphs. Reject invalid relations and size overflow before the affected kernel. Confirm concrete dimensions at dispatch. Run 1000 invocations with varying shapes; verify plan reuse where applicable and that any plan cache stays within its documented limit.

The [runtime-shape contract](../specifications/runtime-shapes.md) and named runtime tests are implemented. The comparative P0 platform measurements are recorded in the [stage report](../../benchmarks/results/dynamic-p0/README.md).

# `REQ-DYN-007`: Execute variable batches and attention sequences

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-002"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-007"
- **Method:** "Differential"
- **Backend:** "Reference and capable backends"

**Priority.** P1.

One prepared model supports variable batch and sequence sizes. The application owns request grouping and may supply padding, masks and explicit cache state.

**Acceptance.** Combine unequal-length requests in different batch sizes; compare each valid position with individual executions. Run a small attention model on variable prompt lengths and successive decode steps with explicit host-managed KV state. Require no model reparse or graph rebuild between compatible calls, and compare outputs and cache with a concrete reference. Require a capability diagnostic from a backend lacking the necessary dynamic shape support.

The [runtime-shape contract](../specifications/runtime-shapes.md) and named runtime tests are implemented. The comparative P0 platform measurements are recorded in the [stage report](../../benchmarks/results/dynamic-p0/README.md).

# `REQ-DYN-008`: Execute typed conditional regions

- **Parents:** ["PRD-001"]
- **Design:** "DES-DYN-003"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-008"
- **Method:** "Reference"
- **Backend:** "Reference"
- **Planned:** true

**Priority.** P2.

An If region chooses a branch using a computed scalar boolean and exposes explicit arguments and compatible results.

**Acceptance.** Run both branches for a condition derived from an intermediate. Compare against an independent conditional calculation. Make the inactive branch fail if invoked and confirm it is skipped. Reject mismatched result signatures, invalid references and implicit captures. Round-trip region signatures and body through the versioned program format.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-DYN-009`: Execute While and Scan with typed carry state

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-003"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-009"
- **Method:** "Reference"
- **Backend:** "Reference"

**Priority.** P2.

Structured loops carry explicitly typed values and expose their final carry and declared scan outputs. The invocation supports a resource or iteration budget.

**Acceptance.** Compare zero, one and several While iterations, empty and variable-length Scan inputs and nested If/While with independent loops. Check results, final carry and shape invariants. Require a controlled budget-exhaustion error. Fail a step and verify externally committed state remains unchanged; retry and compare results. With constant-size carry, increasing loop counts must not retain an iteration-sized history; scan output storage follows the declared output contract.

The forward Scan profile executes a prepared region, validates invariant carry and element shapes and checks an invocation budget. Native tests cover empty, one and several iterations, failed-step retry and bounded retention.

**Open.** While, nested regions and broader loop profiles remain planned.

# `REQ-DYN-010`: Represent reproducible random and recurrent state

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-004"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-010"
- **Method:** "Reference"
- **Backend:** "Reference"
- **Planned:** true

**Priority.** P2.

Select a versioned PRNG algorithm, explicit state representation and uniform, categorical and normal sampling contracts. Existing StatePair and delay history semantics remain supported.

**Acceptance.** Check fixed-seed golden sequences, state advancement, independently seeded or independently owned sessions, checkpoint/resume and failed-step state preservation. Run existing StatePair fixtures including delays. Compare optimized and unoptimized random/state transitions; sampling must retain sequence and never be folded into a constant.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-DYN-011`: Version and advertise program capabilities

- **Parents:** ["PRD-005"]
- **Design:** "DES-DYN-003"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-011"
- **Method:** "Conformance"
- **Backend:** "Reference, Rust and capable framework backends"

**Priority.** P2.

Program interchange, import, backend capability validation, execution and export expose supported region, shape and state features.

**Acceptance.** Execute the same supported If/While/Scan subset in the Reference executor, compiled emitted Rust and at least one framework backend; compare values and states with declared tolerances. Check recursive capability diagnostics for nested unsupported regions, shape expressions and RNG/state requirements. Verify old readers and backends reject unsupported new program features. Import a real framework model with data-dependent branching and looping, diagnose unsupported graph breaks, and inspect DOT and VeX output for region boundaries and control-flow edges.

Runtime version 2 defines the Scan region program and explicit capability negotiation. Reference, compiled standalone Rust and ONNX Runtime are exercised for the approved custom-RNN profile.

**Open.** Broader framework program execution, control flow and region visualization remain planned.

# `REQ-DYN-012`: Represent trainable parameter identities and roles

- **Parents:** ["PRD-001"]
- **Design:** "DES-DYN-005"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-012"
- **Method:** "Integration"
- **Backend:** "Core and capable training backends"
- **Planned:** true

**Priority.** P3.

A training model explicitly identifies trainable parameters and persistent buffers, including shared parameter references.

**Acceptance.** Serialize and emit a model containing a shared parameter, trainable bias and immutable buffer. Compare roles, identity, dtype, shape and values. With and without training-aware optimization require the same forward values, shared parameter identity and no constant folding of trainable weights. Legacy documents retain existing backend parameter conventions.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-DYN-013`: Execute portable framework training steps

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-005"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-013"
- **Method:** "Differential"
- **Backend:** "PyTorch and TensorFlow"
- **Planned:** true

**Priority.** P3.

The framework backends can derive gradients and update declared trainable parameters.

**Acceptance.** Use identical f32 weights, inputs, loss and SGD update for a small model in both frameworks. Compare loss, gradients and updated parameters with independently authored references and each other using specified tolerances. Check checkpoint/reload reproduces the next step, buffers remain fixed and unsupported training or control flow produces diagnostics.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-DYN-014`: Demonstrate interoperable reinforcement learning

- **Parents:** ["PRD-005"]
- **Design:** "DES-DYN-005"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-014"
- **Method:** "Differential"
- **Backend:** "PyTorch or TensorFlow, Reference and Rust"
- **Planned:** true

**Priority.** P3.

A complete DQN application uses G0-IR-described Q and target networks while the host owns CartPole environment, replay and orchestration.

**Acceptance.** Run seeded episodes with varying actions, a replay batch, a verified Bellman target, parameter update and target-network synchronization. Compare several training steps and fixed-seed evaluation with an independently authored DQN given the same transitions. Record the learning curve as supplementary evidence. Export and reimport the trained policy and compare predictions in the static Reference executor and generated Rust.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-DYN-015`: Differentiate a defined native floating-point subset

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-006"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-015"
- **Method:** "Differential"
- **Backend:** "Reference"
- **Planned:** true

**Priority.** P4.

If approved, native reverse-mode differentiation supports an explicitly enumerated f32/f64 subset and shared parameters, and is enabled only for training invocations.

**Acceptance.** Differentiate MatMul, Add, broadcasting, elementary activations, reductions and a loss. Compare with finite differences away from nondifferentiable points and framework gradients; test shared gradient accumulation, StopGradient and unsupported-operation errors. Verify P0 for inference. Before adding differentiable dynamic regions, define and test the tape and memory contract.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.

# `REQ-DYN-016`: Represent runtime-created graph structures

- **Parents:** ["PRD-001"]
- **Design:** "DES-DYN-007"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-016"
- **Method:** "Reference"
- **Backend:** "Reference"
- **Planned:** true

**Priority.** P4.

If a concrete approved use case exceeds structured regions and dynamic dimensions, define the supported runtime graph construction or data-dependent cardinality subset.

**Acceptance.** Demonstrate the approved use case with at least two distinct runtime-created structures and compare numerical results with an independent oracle. Validate generated graph integrity and test reproducible serialization where supported, bounded resource retention and clear diagnostics. Scope variable rank, ragged tensors and arbitrary graph breaks explicitly before implementation.

**Open.** Planned implementation and named acceptance evidence are pending. The related design and public contract must be finalized before implementation.
