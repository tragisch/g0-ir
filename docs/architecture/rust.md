+++
product_id: "G0-IR",
+++

# Standalone Rust emission

# `DES-RUST-001`: Compile emitted source with a fixed oracle

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/backends/rust.rs and BUILD.bazel"

Validate and optimize the fixture before emitting the standalone function. Append the checked-in test to that source in the Bazel action. Review the fixed expected scores independently of the emitter and keep the trace on the assertion in version control.

# `DES-RUST-002`: Generated bindings, schedule and specialization

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/emitters/rust/graph.rs / emit_rust and crates/g0-ir/src/emitters/rust/planning.rs / packed_matrices"
- **Replaces:** ["DES-RUST-003"]

## DES-RUST-002: Bindings and execution order

Assign one unique Rust identifier per value and share it across parameter declarations, operation bodies, results and state wrappers. Emit in topological order using the same order for lifetimes. Return owned vectors, cloning repeated results where needed.

## DES-RUST-003: Kernel and constant selection

Inline common float operations and include shared kernels for other operations. Specialize matrix products according to their dimensions and consumers. Keep packed weights until decoding and preserve the declared scalar width.

# `DES-RUST-004`: Backend modes

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/backends/rust.rs / RustBackend"

Check the executable dtype roles and available payloads before generating code. Normal emission enables mask fusion. The unoptimized path preserves operations while still scheduling their dependencies. Both paths produce standalone Rust with fixed operation order and without runtime graph traversal. Numerical agreement and standalone compilation establish the contract. The [benchmarks](../../benchmarks/RESULTS.md) provide informative timing comparisons.
