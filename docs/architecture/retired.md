+++
product_id: "G0-IR",
+++

# Retired record identities

Historical identifiers remain available to Mantra. Follow the successor links to the active criteria and design.

# `DES-COREAI-002`: Core AI authoring

- **Manual Verification:** true
- **Source:** "plugins/coreai/README.md"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-COREAI-001](backends.md#des-coreai-001-core-ai-validation-and-lowering).

# `DES-NMLIB-002`: Prepared handoff

- **Manual Verification:** true
- **Source:** "plugins/nm_lib/README.md"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-NMLIB-001](backends.md#des-nmlib-001-profile-validation-and-prepared-handoff).

# `DES-CAP-003`: Backend specific restrictions

- **Manual Verification:** true
- **Source:** "docs/specifications/plugin-protocol.md / Backends"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-CAP-002](capabilities.md#des-cap-002-prepared-graph-and-backend-specific-checks).

# `DES-CLI-002`: Reference invocation

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/cli/reference.rs / run_reference_executor"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-CLI-001](cli.md#des-cli-001-command-dispatch-and-reference-invocation).

# `DES-PLG-002`: Rust plugin entry point

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/plugin.rs / serve"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-PLG-001](cli.md#des-plg-001-plugin-process-protocol-and-rust-entry-point).

# `DES-CONF-004`: Compare the corpus with the registries

- **Manual Verification:** true
- **Source:** "docs/specifications/conformance.md / Conformance Corpus"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-CONF-001](conformance.md#des-conf-001-corpus-integrity-and-coverage).

# `DES-TF-003`: SavedModel round trip

- **Manual Verification:** true
- **Source:** "plugins/tensorflow/README.md"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-TF-002](conversion.md#des-tf-002-tensorflow-savedmodel-interchange).

# `DES-OPT-003`: Layout and mask patterns

- **Manual Verification:** true
- **Source:** "docs/specifications/graph.md / Optimization & Backend Handoff"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-OPT-002](optimization.md#des-opt-002-local-and-layout-rewrite-patterns).

# `DES-NUM-002`: Round at storage boundaries

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/halfprec.rs / conversions"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-NUM-001](reference.md#des-num-001-half-precision-conversion-and-storage-boundaries).

# `DES-NUM-004`: Distinguish logical width from storage

- **Manual Verification:** true
- **Source:** "docs/specifications/operations.md / Typing Rules"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-NUM-003](reference.md#des-num-003-logical-types-and-representation-specific-arithmetic).

# `DES-NUM-007`: Partition outputs without splitting sums

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/emitters/rust/helpers/matmul.rs and crates/g0-ir/src/kernels/"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-NUM-006](reference.md#des-num-006-numerical-accumulation-and-independent-output-partitions).

# `DES-BLD-002`: Independent discovery

- **Manual Verification:** true
- **Source:** "docs/native-tests.md"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-BLD-001](release.md#des-bld-001-pinned-builds-and-independent-test-discovery).

# `DES-REL-003`: Distribution approvals

- **Manual Verification:** true
- **Source:** "Cargo.toml and https://github.com/tragisch/vex-format/tree/v0.1.0"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-REL-002](release.md#des-rel-002-distribution-contents-and-dependency-approvals).

# `DES-REL-004`: Registry resolution

- **Manual Verification:** true
- **Source:** "Cargo.toml and tools/mantra/README.md"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-REL-001](release.md#des-rel-001-independent-consumer-and-registry-boundary).

# `DES-RUST-003`: Kernel and constant selection

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/emitters/rust/planning.rs / packed_matrices"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-RUST-002](rust.md#des-rust-002-generated-bindings-schedule-and-specialization).

# `DES-WGT-002`: Integrity and resolution

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/weights.rs / FileWeightResolver"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-WGT-001](weights.md#des-wgt-001-weight-package-structure-integrity-and-resolution).

# `DES-QNT-002`: Packed decoding

- **Manual Verification:** true
- **Source:** "docs/specifications/weights.md / .girw Weight Packages (v2)"
- **Deprecated:** true
- **Consolidated:** true

Consolidated into [DES-QNT-001](weights.md#des-qnt-001-quantized-representation-and-decoding).
