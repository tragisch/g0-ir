+++
product_id: "G0-IR",
+++

# Standalone Rust emission

# `REQ-RUST-001`: Execute the generated MLP

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-001"
- **Source:** "crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json and crates/g0-ir/tests/support/generated_mlp.rs"
- **Method:** "Golden"
- **Backend:** "Rust"

The default Rust output for the execution MLP must compile and reproduce its two reference scores.

**Acceptance.** Compile the emitted source and run it with [1, 2]. The first two scores must differ from 0.8859476 and 0.1140524 respectively by less than 10⁻⁶.

# `REQ-RUST-002`: Distinct bindings and tuple ownership

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-002"
- **Source:** "crates/g0-ir/src/emitters/rust/graph.rs / emit_rust"
- **Method:** "Golden"
- **Backend:** "Rust"

User names can be absent, keywords or identical after sanitization. Output order and ownership must survive renaming.

**Acceptance.** Compile a float and bool tuple in both modes with three colliding spellings and an unnamed input. Mutate one returned vector and check the duplicate and original input. Exercise keywords, a step input named state, a helper name, Unicode outside Rust identifiers and collisions with generated delay fields.

# `REQ-RUST-003`: Dependency order

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-002"
- **Source:** "crates/g0-ir/src/emitters/rust/graph.rs / emit_rust"
- **Method:** "Differential"
- **Backend:** "Rust"

Valid node IDs do not imply execution order.

**Acceptance.** Swap producer and consumer records in a valid graph. Compile both modes and compare the results with the executor.

# `REQ-RUST-004`: Standalone kernel selection and specialization

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-002"
- **Source:** "crates/g0-ir/src/emitters/rust/graph.rs / emit_rust and crates/g0-ir/src/emitters/rust/planning.rs / packed_matrices"
- **Method:** "Differential"
- **Backend:** "Rust"
- **Replaces:** ["REQ-RUST-005"]

## REQ-RUST-004: Standalone kernels

Generated programs must execute without linking G0-IR.

**Acceptance.** Omit the kernel module for plain ReLU. Compile both modes for arithmetic, reductions, batched products, shapes, convolution and normalization. Compare each element with the executor within 1e-5.

## REQ-RUST-005: Private matrix packing

Panel packing may change the physical layout only for eligible private weights.

**Acceptance.** Check a single row with 96 columns against 67 columns and two rows. Compare both modes with the executor and disable packing when returning the weight.

# `REQ-RUST-006`: Typed and double precision results

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-002"
- **Source:** "crates/g0-ir/src/backends/rust.rs / RustBackend"
- **Method:** "Differential"
- **Backend:** "Rust"
- **Replaces:** ["REQ-RUST-007"]

## REQ-RUST-006: Typed results

Boolean and integer values must preserve their types and logical widths.

**Acceptance.** Compile both modes for comparisons, casts, wrapping int32 and int64 arithmetic and ArgMax. Compare exact results with controlled vectors.

## REQ-RUST-007: Double precision

Generated float64 operations must retain double precision across kernel boundaries.

**Acceptance.** Compare raw output bits with the executor in both modes and run a reduction over 4096 embedded doubles.

# `REQ-RUST-008`: Embedded weights

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-002"
- **Source:** "crates/g0-ir/src/backends/rust.rs / RustBackend"
- **Method:** "Differential"
- **Backend:** "Rust"

Resolved weights must be usable by standalone code.

**Acceptance.** Inspect small literals, large byte arrays and packed quantized payloads. Run large and packed cases in both modes against the executor.

# `REQ-RUST-009`: Stateful wrapper

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-002"
- **Source:** "crates/g0-ir/src/emitters/rust/state.rs / emit_state_step"
- **Method:** "Differential"
- **Backend:** "Rust"

Generated steps preserve feedback across calls.

**Acceptance.** Compare six output vectors and the final ordered history bitwise against the executor with optimization on and off. Check a mixed-type wrapper and delayed fields that collide with user names.

# `REQ-RUST-010`: Executable restrictions

- **Parents:** ["PRD-005"]
- **Design:** "DES-RUST-004"
- **Source:** "crates/g0-ir/src/backends/rust.rs / RustBackend"
- **Method:** "Integration"
- **Backend:** "Rust"

Reject unsupported arguments, unresolved or malformed weights and roles beyond the profile.

**Acceptance.** Reject extra arguments in both modes, missing and wrong-sized packed data and integer Exp even when the profile admits it. Reject overflowing tensor counts and storage sizes before optimized or unoptimized emission.

# `REQ-RUST-011`: Optimization switch

- **Parents:** ["PRD-002"]
- **Design:** "DES-RUST-004"
- **Source:** "crates/g0-ir/src/backends/rust.rs / RustBackend"
- **Method:** "Conformance"
- **Backend:** "Rust"

Both code paths must preserve accepted corpus results while respecting pass selection.

**Acceptance.** Check dead work and mask fusion in the source and compile and run every accepted corpus graph against the expected outputs in both modes.
