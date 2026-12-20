+++
product_id: "G0-IR",
+++

# Build and distribution

# `DES-BLD-001`: Pinned builds and independent test discovery

- **Manual Verification:** true
- **Source:** ".github/CONTRIBUTING.md / Development environment and docs/native-tests.md"
- **Replaces:** ["DES-BLD-002"]

## DES-BLD-001: Pinned builds

Bazelisk selects Bazel. Register the Rust toolchain for Bazel targets and supply its compiler and standard library to code generation tests. Keep the rustup channel synchronized.

## DES-BLD-002: Independent discovery

Join native libtest cases by target and name against Cargo discovery. Only Bazel generates the extra golden case. Opt into framework environments and the native archive separately.

# `DES-REL-001`: Independent consumer and registry boundary

- **Manual Verification:** true
- **Source:** "docs/specifications/versioning.md / Versioning & Stability and Cargo.toml and Cargo.toml and tools/mantra/README.md"
- **Replaces:** ["DES-REL-004"]

## DES-REL-001: Consumer boundary

Build an independent application with the packaged public API. Exercise stable re-exports, constructors and wildcard matching. Pin wire versions separately from the crate version.

## DES-REL-004: Registry resolution

A separate consumer declares only an exact g0-ir version. Cargo 1.99.1 stages package archives and their index during packaging. Resolve them offline through a fresh Cargo home to obtain a lockfile. After publication, resolve the same lockfile and checksums from crates.io with a second empty Cargo home. Both paths run the same application on both compilers without path dependencies or patches.

# `DES-REL-002`: Distribution contents and dependency approvals

- **Manual Verification:** true
- **Source:** "Cargo.toml and README.md and Cargo.toml and https://github.com/tragisch/vex-format/tree/v0.1.0"
- **Replaces:** ["DES-REL-003"]

## DES-REL-002: Archive isolation

Check the G0-IR manifest against its workspace location and the independently published vex-format manifest against the approved registry source and archive checksum. Every normal edge must lead to another approved manifest. This covers transitive dependencies even on platforms and features outside the current build. Check the actual consumer resolution separately from the declarations.

## DES-REL-003: Distribution approvals

Review additions to `CRATES` in [the release checks](../../tools/release/release.py) together with the purpose and independent Bazel tests. Registry sources and the published archive checksum are verified explicitly. Workspace membership alone grants no approval.

| Crate | Approved purpose |
| --- | --- |
| g0-ir | Graph representation, validation, execution and CLI |
| vex-format | Encode editable VeX documents from positioned nodes and edges independently of G0-IR |
