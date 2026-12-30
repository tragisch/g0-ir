+++
product_id: "G0-IR",
+++

# Dynamic computation design

The [requirements](../requirements/dynamic-computation.md) specify stages and acceptance evidence. Runtime shapes (P1) and the first Scan region (P2) have versioned contracts. Additional program and training contracts remain subject to design review. The approved Scan contracts are REQ-DYN-009 and REQ-DYN-011; general While and nested control flow and broader program capabilities/visualization are planned as REQ-DYN-017 and REQ-DYN-018.

# `DES-DYN-001`: Preserve the direct static path

- **Manual Verification:** true
- **Source:** "docs/requirements/dynamic-computation.md / REQ-DYN-001, REQ-DYN-002, REQ-DYN-003, REQ-DYN-004"

Retain the concrete typed DAG, prepared static schedule and existing memory plan. Keep program dispatch, symbolic shape binding and training work in the new opt-in execution paths. Reuse existing kernels and standalone Rust emission. Existing JSON documents and backend profiles retain their semantics. Dynamic program support uses explicit versioning and capability negotiation.

The static Reference constructor retains the topological order from validation and builds lifetimes from that schedule. The [Scan-stage comparison](../../benchmarks/results/scan-p3/README.md) records the preparation correction and regression measurements.

Use the existing static corpus and [paired benchmark protocol](../../benchmarks/README.md) at every stage. Compare the original baseline and preceding stage on Apple Silicon and Linux x86-64, controlling revision, inputs, weights, compiler, warm-up and measurement configuration. Measure preparation and warm execution separately, including p50, p95, allocations and payload budgets. The proposed stage review threshold is a reproducible p50 or p95 regression greater than both 5% and 50 ns per execution (1 µs for preparation). Investigate and correct or explicitly decide on such a regression. Structural P0 acceptance applies independently of timing. Timing remains informational for the existing release gate until a separate change to that contract is approved.

# `DES-DYN-002`: Bind symbolic dimensions at invocation boundaries

- **Manual Verification:** true
- **Source:** "docs/requirements/dynamic-computation.md / REQ-DYN-005, REQ-DYN-006, REQ-DYN-007, REQ-DYN-019"

Keep existing load-time templates. Introduce a versioned fixed-rank symbolic signature for runtime-variable inputs and propagate constraints through supported operations. Bind and check concrete dimensions before kernel execution, including checked element and byte counts. Keep static dimensions specialized. A dynamic model may retain compatible prepared plans, with a documented finite retention bound. Request scheduling and batching policy belong to the host. Output shapes and explicit KV-cache state remain typed.

The [runtime-shape contract](../specifications/runtime-shapes.md) specifies runtime version 1, shape binding, an eight-plan session cache, CLI specialization and explicit backend capability negotiation.
A load-time template converts into a runtime version 1 envelope in the core
(`template_to_runtime`, `RuntimeGraph::from_template`); the envelope keeps the
template's graph unchanged, so frontends without their own runtime writer, such
as PyTorch, reach dynamic execution.

# `DES-DYN-003`: Compose typed regions and structured control flow

- **Manual Verification:** true
- **Source:** "docs/requirements/dynamic-computation.md / REQ-DYN-008, REQ-DYN-009, REQ-DYN-011, REQ-DYN-017, REQ-DYN-018"

Represent programs as typed regions containing acyclic dataflow graphs. Region arguments and results define boundaries and captures are explicit. If selects exactly one region. While and Scan transport explicit carry values and maintain declared shape invariants. Dispatch occurs at region boundaries; reusable static regions continue through their prepared paths. Bound work through invocation budgets and release temporary values after their final use. The program format, importer, compiler, visualization and capability checks describe region ownership, nested features and supported combinations explicitly.

The [Scan program contract](../specifications/scan-program.md) specifies the first supported region and its invocation budget, carry ownership and output shapes. The [region program contract](../specifications/region-program.md) (runtime version 3) adds nestable If and While regions over concrete graphs on the reference executor: names are defined once per region, nested regions see only their inputs, and one budget bounds all While iterations of an invocation.

# `DES-DYN-004`: Model random sampling as explicit state transitions

- **Manual Verification:** true
- **Source:** "docs/requirements/dynamic-computation.md / REQ-DYN-010"

A versioned deterministic PRNG state is supplied to and returned from sampling. Fix seed mapping, algorithms and distribution semantics before implementation. Preserve existing StatePair behavior. State commits occur after successful steps and each session owns its state. Optimizer rewrites preserve observable sampling order and state transitions.

# `DES-DYN-005`: Separate parameter identity from training execution

- **Manual Verification:** true
- **Source:** "docs/requirements/dynamic-computation.md / REQ-DYN-012, REQ-DYN-013, REQ-DYN-014"

Represent trainable parameters, shared identities and immutable buffers explicitly. Preserve parameter identity through training-aware transformations and serialization. Delegate differentiation and optimizer steps to capable framework backends in P3. A trained checkpoint can produce a static inference graph with the resulting weights. Host applications own environments, replay buffers and training orchestration. Use the same portable model for independently checked PyTorch/TensorFlow updates and the DQN example.

# `DES-DYN-006`: Add native differentiation as an optional program capability

- **Manual Verification:** true
- **Source:** "docs/requirements/dynamic-computation.md / REQ-DYN-015"

After separate approval, define reverse-mode derivative contracts for an enumerated floating-point subset with accumulation across shared uses and explicit gradient stopping. Keep tape storage, gradient dispatch and parameter updates within opt-in training execution. Scope differentiated control flow and its storage contract separately.

# `DES-DYN-007`: Scope runtime graph generation by demonstrated use

- **Manual Verification:** true
- **Source:** "docs/requirements/dynamic-computation.md / REQ-DYN-016"

Evaluate use cases against typed regions and runtime dimensions before choosing a representation. Any approved construction model must define value identity, validation, serialization boundaries, execution and bounded retained plans. Variable rank, ragged tensors and framework graph breaks require explicit scope decisions.
