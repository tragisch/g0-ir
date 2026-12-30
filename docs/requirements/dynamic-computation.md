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

The static baseline snapshot, historical JSON layout, cycle rejection and existing example source/build checks form the acceptance suite.

# `REQ-DYN-002`: Retain the prepared static execution path

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-001"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-002"
- **Method:** "Integration"
- **Backend:** "Reference and Rust"

**Priority.** P0.

Static execution continues to reuse its prepared dependency schedule and lifetimes without runtime shape binding, graph reconstruction, program dispatch or gradient tape management.

**Acceptance.** Inspect the cached schedule and lifetimes across repeated execute and execute_step calls and compare their order and storage with preparation. Instrument the static path and require zero shape-binding, graph-rebuilding, region-dispatch and tape events. Repeat with standalone generated Rust.

The prepared schedule and lifetimes are checked across repeated execution and state steps. Positive controls exercise shape binding, specialization and Scan dispatch; static calls record zero events. Standalone Rust is compiled and repeatedly executed with identical source to the P0 fixture. Gradient tapes are absent from this profile.

# `REQ-DYN-003`: Preserve static allocation and resource estimates

- **Parents:** ["PRD-006"]
- **Design:** "DES-DYN-001"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-003"
- **Method:** "Differential"
- **Backend:** "Reference and Rust"

**Priority.** P0.

The statically determined memory plan and warm execution allocation behavior remain stable.

**Acceptance.** For the existing static conformance corpus compare slot IDs, capacities, inclusive lifetimes and constant, state and temporary payload budgets with the starting revision. With identical inputs and backend configurations compare per-call heap allocation counts of warm Reference and generated Rust execution. Require no additional allocations.

The acceptance suite compares the static plan snapshot and warm calling-thread allocation counts and bytes for all 40 corpus cases in both optimization modes against separately captured native P0 baselines. The release checker also validates every paired [P0](../../benchmarks/results/dynamic-p0/README.md) and [Scan-stage](../../benchmarks/results/scan-p3/README.md) measurement, including process-wide allocation counters and unchanged standalone source hashes.

# `REQ-DYN-004`: Preserve static backend and optimization contracts

- **Parents:** ["PRD-005"]
- **Design:** "DES-DYN-001"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-004"
- **Method:** "Conformance"
- **Backend:** "Core and existing backends"

**Priority.** P0.

The existing static capability, optimization, runtime and dependency contracts remain compatible.

**Acceptance.** Compare each existing profile acceptance and rejection result. Run optimized and unoptimized corpus graphs and compiled standalone Rust against their existing numerical oracles and tolerances. Exercise existing plugin protocols without new mandatory fields. Inspect the core Cargo dependency graph and require zero third-party Rust dependencies.

Acceptance compares all five existing CLI backend profiles and their optimized/unoptimized corpus decisions with the P0 fixture. Runtime envelope advertisements are additive and excluded from the static profile comparison. The tests also compare emitted Rust source, numerical conformance, legacy plugin profiles, plugin execution and the package dependency contract.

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

**Priority.** P2.

An If region chooses a branch using a computed scalar boolean and exposes explicit arguments and compatible results.

**Acceptance.** Run both branches for a condition derived from an intermediate. Compare against an independent conditional calculation. Make the inactive branch fail if invoked and confirm it is skipped. Reject mismatched result signatures, invalid references and implicit captures. Round-trip region signatures and body through the versioned program format.

The [region program contract](../specifications/region-program.md) (runtime version 3) and `RegionSession` implement If regions on the reference executor; `crates/g0-ir/tests/regions.rs` holds the acceptance tests. Backends do not advertise version 3.

# `REQ-DYN-009`: Execute forward Scan with typed carry state

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-003"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-009"
- **Method:** "Reference"
- **Backend:** "Reference"

**Priority.** P2.

The approved forward axis-0 Scan carries one explicitly typed float32 value and exposes its final carry and stacked outputs. The invocation supports an iteration budget.

**Acceptance.** Compare empty, one and variable-length Scan inputs with an independent recurrence. Check results, final carry and shape invariants. Require a controlled budget-exhaustion error. Fail a step and verify externally supplied carry remains unchanged; retry and compare results. With constant-size carry, the measured temporary peak excluding the declared scan output bytes must stay bounded across increasing iteration counts.

The acceptance tests cover empty, one and several iterations, invalid signatures, budget, failed-step retry and measured peak retention. General While and nested regions remain governed by REQ-DYN-017.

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

Runtime version 2 declares the approved forward Scan region profile and its backend capabilities.

**Acceptance.** Import the custom ONNX Scan RNN, execute it in the Reference executor and compiled emitted Rust, and compare the results and final carry with the independent recurrence and ONNX Runtime for positive lengths. Check advertised runtime version 2, rejection by a legacy backend and static reader, invariant carry signatures, and diagnostics for unsupported axis direction, implicit captures and nested regions.

Reference, compiled standalone Rust and ONNX Runtime are exercised for the approved custom-RNN profile. Broader framework programs and region visualization remain governed by REQ-DYN-018.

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


# `REQ-DYN-017`: Execute While and nested control-flow regions

- **Parents:** ["PRD-002"]
- **Design:** "DES-DYN-003"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-009 (deferred scope)"
- **Method:** "Reference"
- **Backend:** "Reference"

**Priority.** P2.

General structured loops carry explicitly typed values with a controlled invocation budget.

**Acceptance.** Compare zero, one and several While iterations and nested If/While with independent loops. Check results, final carry, shape invariants and controlled budget exhaustion. Verify failed-step retry and transactional external state. Require constant carry memory across increasing iteration counts; declared outputs may grow accordingly.

`RegionSession` implements While and nested If/While regions on the reference executor ([region program](../specifications/region-program.md)); `crates/g0-ir/tests/regions.rs` and `static_allocations.rs` hold the acceptance tests. Backends do not advertise version 3.

# `REQ-DYN-018`: Advertise broader program capabilities and region visualization

- **Parents:** ["PRD-005"]
- **Design:** "DES-DYN-003"
- **Source:** "docs/plans/dynamic-computation.md / REQ-DYN-011 (deferred scope)"
- **Method:** "Conformance"
- **Backend:** "Reference, Rust and capable framework backends"
- **Planned:** true

**Priority.** P2.

Programs expose supported nested region, shape, state and RNG features through versioned capabilities, import, execution, export and visualization.

**Acceptance.** Execute the same supported If/While/Scan subset in Reference, compiled emitted Rust and at least one native framework backend; compare values and states within declared tolerances. Check recursive diagnostics for unsupported nested regions, shape expressions and RNG/state requirements, including rejection by older readers and backends. Import a real framework model with data-dependent branching and looping, diagnose graph breaks, and inspect DOT and VeX output for region boundaries and control-flow edges.

**Open.** Broader framework program execution, graph-break diagnostics and program-region visualization remain planned.

# `REQ-DYN-019`: Load framework templates as runtime graphs

- **Parents:** ["PRD-001"]
- **Design:** "DES-DYN-002"
- **Source:** "docs/plans/cubecl-dynamic.md / D4; docs/specifications/runtime-shapes.md"
- **Method:** "Conformance"
- **Backend:** "Core and PyTorch frontend"

**Priority.** P1.

A load-time template with symbolic dimensions can be converted once into a runtime version 1 model, so frontends other than ONNX reach dynamic execution.

**Acceptance.** Convert a PyTorch export with symbolic batch and sequence size and run it with several shapes in one RuntimeSession. For each shape the specialized graph and results equal those of the same template bound with `--dim`. Symbols, expressions, dynamic attributes, int64 shape constants, ports and weight references are preserved. A template whose symbol does not occur directly in an input dimension returns an error that names the symbol. Existing templates and `--dim` keep their behavior.

**Implementation.** `serialization::json::template_to_runtime` writes the template's graph unchanged into a runtime version 1 envelope whose symbols have no bounds, and checks it with the runtime reader. `RuntimeGraph::from_template` loads a template in one step. The fixture `tests/fixtures/pytorch-template.json` is a PyTorch export with symbolic `B` and `S` (attention with a two-head reshape, LayerNorm and a `B*S` output), written by `plugins/pytorch/make_template_fixture.py`. Fault injection: `evidence/dynamic/d4-templates/`.
