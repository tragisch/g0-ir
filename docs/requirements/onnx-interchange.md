+++
product_id: "G0-IR",
+++

# ONNX interchange

Priorities are ONNX-specific. The [plugin guide](../../plugins/onnx/README.md) lists the supported profile and the [design](../architecture/onnx-interchange.md) its scope; `REQ-DYN-001`–`REQ-DYN-004` remain separate static protection gates. Static, runtime-shape and forward Scan conversion are implemented for the approved profile.

# `REQ-ONNX-001`: Define a versioned profile and representative corpus

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-001"
- **Source:** "plugins/onnx/README.md / Reproduce the corpus"
- **Method:** "Conformance"
- **Backend:** "ONNX plugin"

**Priority.** P0.

Define the tested ONNX and G0-IR interchange subset before implementation. ONNX `ai.onnx` opset 18 is the starting proposal, not a confirmed compatibility claim.

**Acceptance.** Pin Python, ONNX, ONNX Runtime, ONNX IR and opset versions. Publish separate import/export matrices for operators, versions, attributes, operand roles, dtypes, shapes, weight forms and rejections. Inventory a reproducible MLP, CNN and variable-shape attention model, with framework-exported MLP and attention, plus shape computation, multiple typed ports, inline/external weights, fixed zero, unknown and repeated dimensions, invalid shape relations and zero-valued attributes. Record provenance, license, generator, versions, inputs and expected results; identify missing operators before claiming the profile.

The [P0 profile and reproducible corpus](../../plugins/onnx/README.md) record the versions, operation inventory and independent reference checks. Import accepts ONNX IR 8 to 10 with opset 18, since `torch.onnx.export` writes IR 8; export writes IR 10. A framework export of a transformer block with dynamic batch and sequence size, which computes its reshape targets with Shape, Gather, Unsqueeze and Concat, is imported and checked against ONNX Runtime and in both directions.

# `REQ-ONNX-002`: Integrate an optional ONNX plugin and its files

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-001"
- **Source:** "plugins/onnx/README.md / Protocol and files; docs/specifications/plugin-protocol.md"
- **Method:** "Integration"
- **Backend:** "ONNX plugin"

**Priority.** P0.

Use the official ONNX package outside the Rust core; define the frontend/backend protocol, binary output and external data contract.

**Acceptance.** Specify and test discovery, capability query, stdin/stdout/stderr, exit codes, `--out`, `--weights`, `--no-optimize` and missing optional packages. Test ONNX external data and `.girw` separately. Reject missing, truncated, inconsistent or out-of-bound external data with diagnostics; failed export must not report an incomplete model as successful. Specify and version any necessary protocol or weight changes. Verify `REQ-DYN-001`–`REQ-DYN-004` independently.

The [protocol and file contract](../../plugins/onnx/README.md#protocol-and-files), CLI and file tests cover the supported boundary. Separate static regression evidence is recorded in the [Dynamik-P0 report](../../benchmarks/results/dynamic-p0/README.md).

# `REQ-ONNX-003`: Export supported static graphs to ONNX

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-002"
- **Source:** "plugins/onnx/README.md / Export matrix"
- **Method:** "Conformance"
- **Backend:** "ONNX plugin, ONNX Runtime and Reference"

**Priority.** P1; depends on ONNX P0.

Export the declared static inference subset, including Input, Constant and the MLP/CNN variants of MatMul, Add, ReLU and Conv2D, with exact or verified decomposed semantics.

**Acceptance.** Pin one accepted/rejected verdict for every G0-IR conformance case; checker-validate and execute every accepted ONNX model. Compare with the reference executor using identical inputs and weights: port names/order/count, shape and dtype match; integer/bool values are exact and floats meet specified `atol`/`rtol` and existing NaN/infinity rules. Cover multiple outputs, inline/external weights and optimized/unoptimized graphs. Unsupported cases return capability errors without a successful invalid export.

Static lowering is checked against the pinned verdicts for all 40 cases in both modes. The numerical tests include the distinct NaN behavior of ReLU and exact integer and Boolean outputs.

# `REQ-ONNX-004`: Import supported static ONNX models

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-002"
- **Source:** "plugins/onnx/README.md / Import matrix"
- **Method:** "Differential"
- **Backend:** "ONNX plugin, ONNX Runtime and Reference"

**Priority.** P1; depends on ONNX P0.

Import only the declared static inference subset, preserving ports, constants and weights. Accept Gemm attributes only where scaling and transposition are represented or correctly decomposed.

**Acceptance.** Import a framework-exported MLP and CNN, validate the G0-IR graphs and compare Reference results with ONNX Runtime using the typed numerical contract of `REQ-ONNX-003`. Cover inline/external weights and optimized/unoptimized execution. Reject unsupported domains, opsets and operator variants, missing weights, incompatible types and unresolved shapes with model location and reason.

The framework-exported MLP and CNN, independent ONNX Runtime comparison, inline and external files and unsupported-profile diagnostics are exercised in the CLI tests.

# `REQ-ONNX-005`: Verify interchange in both directions and CI

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-002"
- **Source:** "plugins/onnx/README.md / Reproduce the corpus"
- **Method:** "Differential"
- **Backend:** "ONNX plugin, ONNX Runtime and Reference"

**Priority.** P1; depends on `REQ-ONNX-003` and `REQ-ONNX-004`.

Roundtrips preserve the public contract and behavior of the supported subset; independent comparisons prevent matching converter errors from masking a failure.

**Acceptance.** Test ONNX → G0-IR → ONNX and G0-IR → ONNX → G0-IR for the declared subset. Compare original ONNX against imported G0-IR and original G0-IR against exported ONNX independently, not protobuf bytes or internal graph identity. Exercise CLI discovery, capabilities, streams, output files, weights and failures. CI installs optional packages and fails if required Runtime execution or conformance cases are skipped.

The acceptance suite exercises both static roundtrip directions, independent execution, capability discovery, output files, external weights and failure paths. The ONNX CI runner requires the complete declared test inventory and fails on missing, unexpected, failed or skipped cases.

# `REQ-ONNX-006`: Preserve dynamic dimension contracts

- **Parents:** ["PRD-003"]
- **Design:** "DES-ONNX-003"
- **Source:** "plugins/onnx/README.md / Import matrix; docs/specifications/runtime-shapes.md"
- **Method:** "Conformance"
- **Backend:** "ONNX plugin and Reference"

**Priority.** P2; depends on ONNX P1 and `REQ-DYN-005`–`REQ-DYN-007`.

Preserve fixed, unknown and named dimensions and supported constraints in both directions. Specialization is explicit; unrepresentable relationships are rejected rather than weakened.

**Acceptance.** Import and export `[0,4]`, `[?,4]`, `[B,4]` and repeated `B` without conflation. Fixed zero rejects a positive size; unknown stays unknown. Reject conflicting bindings, negative sizes and overflow before kernel or allocation with tensor/dimension diagnostics. Do not interpret an ONNX name as arithmetic or emit a constrained expression as an unconstrained name. Check both dynamic roundtrips and retain existing template behavior.

The [runtime-shape contract](../specifications/runtime-shapes.md) and dynamic roundtrip tests preserve the supported dimension forms. Unrepresentable constraints are diagnosed.

# `REQ-ONNX-007`: Exchange runtime shape computations and attention

- **Parents:** ["PRD-002"]
- **Design:** "DES-ONNX-003"
- **Source:** "plugins/onnx/README.md / Import matrix; docs/specifications/runtime-shapes.md"
- **Method:** "Differential"
- **Backend:** "ONNX plugin, ONNX Runtime and Reference"

**Priority.** P2; depends on `REQ-ONNX-006`.

Translate the declared Shape/Gather/Concat/Reshape subset or specialize proven constants exactly; reject unsupported dynamic cardinality, rank and shape subgraphs.

**Acceptance.** Verify runtime shape inputs and supported opset-specific Reshape `0`/`-1` semantics; reject unsupported variants. Load an imported attention model once and run `(B,S)=(1,3),(4,7),(2,1),(1,3)` against ONNX Runtime. Compare an exported dynamic model against the reference executor at multiple sizes. Check output types, shapes and numerical results and preserve public dynamic contracts in both roundtrips. Verify bounded plans, overflow and static-path invariants through the existing dynamic gates.

Shape-vector and attention cases are covered by runtime and independent ONNX Runtime tests, including repeated invocation of one imported model. Static benchmark evidence is recorded independently.

# `REQ-ONNX-008`: Exchange supported structured control flow

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-004"
- **Source:** "plugins/onnx/README.md / P3 Custom-RNN; docs/specifications/scan-program.md"
- **Method:** "Differential"
- **Backend:** "ONNX plugin, ONNX Runtime and Reference"

**Priority.** P3; depends on dynamic P2 and an identified model. If, Loop and Scan are rejected before this stage.

**Acceptance.** For the approved custom forward Scan RNN, specify region signatures, explicit carry, termination budget and shape invariants. Compare one and several iterations, final carry and outputs with ONNX Runtime in both conversion directions. Compare zero iterations with an independent recurrence in both G0-IR conversion paths and compiled Rust. The pinned ONNX Runtime may either return the identical empty output or report the known empty-input slicing failure. Reject invalid signatures, implicit captures, unsupported direction and nested regions. StatePair must remain distinct from Scan.

The [Scan program contract](../specifications/scan-program.md) defines the accepted boundary. General If/Loop/nested region interchange and empty-sequence ONNX Runtime parity remain governed by REQ-ONNX-009 and REQ-ONNX-010.


# `REQ-ONNX-009`: Exchange additional structured control-flow regions

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-004"
- **Source:** "docs/specifications/region-program.md"
- **Method:** "Differential"
- **Backend:** "ONNX plugin, ONNX Runtime and Reference"
- **Planned:** true

**Priority.** P3, after a concrete target model is approved.

**Acceptance.** Specify region signatures, captures, carry, termination and shape invariants for each approved additional operator. Compare both If branches and prove the inactive branch is not executed. Compare zero, one and several Loop/Scan iterations and final carry and outputs with ONNX Runtime. Test both conversion directions, nesting and invalid signatures; map captures explicitly or reject them. Never silently equate StatePair with an ONNX loop.

**Open.** General If, Loop and nested region interchange remain planned.

# `REQ-ONNX-010`: Verify empty Scan sequences with ONNX Runtime

- **Parents:** ["PRD-005"]
- **Design:** "DES-ONNX-004"
- **Source:** "plugins/onnx/README.md / P3 Custom-RNN; docs/specifications/scan-program.md"
- **Method:** "Differential"
- **Backend:** "ONNX Runtime and Reference"
- **Planned:** true

**Priority.** P3, dependent on a suitable ONNX Runtime version.

**Acceptance.** Execute the source and exported ONNX custom RNN with a zero-length scan sequence, compare final carry, empty output shape, dtype and values with independent recurrence and G0-IR execution, and require success on both native platforms.

**Open.** ONNX Runtime 1.32.0 fails on empty Scan input; the ONNX 1.24.0 reference evaluator also fails. Runtime version 2 independently verifies the empty-sequence contract.
