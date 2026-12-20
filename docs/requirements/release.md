+++
product_id: "G0-IR",
+++

# Build and distribution

# `REQ-BLD-001`: Host tool versions

- **Parents:** ["PRD-009"]
- **Design:** "DES-BLD-001"
- **Source:** ".github/CONTRIBUTING.md / Development environment"
- **Method:** "Integration"

The release checks must use Bazel 9.3.3 and Rust 1.99.1.

**Acceptance.** Verify both reported versions on each CI host.

# `REQ-BLD-002`: Generated program compiler

- **Parents:** ["PRD-009"]
- **Design:** "DES-BLD-001"
- **Source:** "docs/native-tests.md"
- **Method:** "Integration"

Native Bazel tests must use the registered compiler for emitted programs.

**Acceptance.** Check rustc 1.99.1 in the test runfiles and compile and execute the Rust corpus in both modes.

# `REQ-BLD-003`: Native test discovery

- **Parents:** ["PRD-009"]
- **Design:** "DES-BLD-001"
- **Source:** "docs/native-tests.md"
- **Method:** "Integration"

Bazel and Cargo must discover the same native cases for the selected features, apart from the generated golden test.

**Acceptance.** Reject missing, extra or duplicate identities and require exactly one more Bazel case. Include the C session only with its archive.

# `REQ-REL-001`: Packaged public API

- **Parents:** ["PRD-009"]
- **Design:** "DES-REL-001"
- **Source:** "docs/specifications/versioning.md / Versioning & Stability and Cargo.toml"
- **Method:** "Integration"

An independent consumer must compile and run on Rust 1.85.0 and 1.99.1.

**Acceptance.** Use public constructors and a wildcard match. Check layout, profile and plugin versions. Round-trip, validate, optimize, emit and execute a graph with expected scores [0, 2]. A second consumer reads a hand-authored v4 document derived from the public specification and checks two independent numerical examples, in declared output order, before and after optimization. Run both against the staged crates on both compilers.

# `REQ-REL-002`: Crate contents

- **Parents:** ["PRD-009"]
- **Design:** "DES-REL-002"
- **Source:** "Cargo.toml"
- **Method:** "Integration"

Ship the library, binary source, readme and MIT license independently of framework plugins and verification tools.

**Acceptance.** Check the unpacked crate for required files, its package readme and all relative Markdown links; verify versioned documentation, G0-IR's MIT license and citation metadata, the published dependency's declared licenses, and the Bazel package identities and MIT license metadata attached to G0-IR and its dependency. Exclude plugins, Mantra, third-party tools, CI and Bazel build files.

# `REQ-REL-003`: Third party isolation

- **Parents:** ["PRD-009"]
- **Design:** "DES-REL-002"
- **Source:** "README.md and Cargo.toml"
- **Method:** "Integration"

G0-IR and every first-party crate it uses must be free of direct and transitive third-party normal Rust dependencies.

**Acceptance.** Check every normal dependency in the distribution, including optional and target-specific declarations. Reject unapproved names and sources even behind an approved crate. Check the resolved consumer graph as well.

# `REQ-REL-004`: Zero normal dependencies

- **Deprecated:** true
- **Parents:** ["PRD-009"]
- **Design:** "DES-REL-002"
- **Source:** "docs/requirements/inventory.md / REL"
- **Method:** "Integration"

The original distribution target also excludes first-party normal dependencies.

**Acceptance.** Require an empty normal dependency list for g0-ir.

**Retired.** Counting crates penalized extracting reusable functionality. REQ-REL-003 excludes third parties and REQ-REL-005 governs first-party crates.

# `REQ-REL-005`: Approved first-party crates

- **Replaces:** ["REQ-REL-004"]
- **Parents:** ["PRD-009"]
- **Design:** "DES-REL-002"
- **Source:** "docs/requirements/inventory.md / REL"
- **Method:** "Integration"

Each distributed crate needs an explicit approval, a distinct purpose and independent tests. All crates must support the same minimum Rust version and host platforms.

**Acceptance.** Review the purpose of each approved crate. Match its name and location, require its own passing Bazel test target and build the complete distribution on Rust 1.85.0 and 1.99.1 on macOS arm64 and Linux x86-64.

# `REQ-REL-006`: Resolve the published distribution

- **Parents:** ["PRD-009"]
- **Design:** "DES-REL-001"
- **Source:** "Cargo.toml and docs/specifications/versioning.md / Versioning & Stability"
- **Method:** "Integration"

An application outside the workspace must resolve the complete release by g0-ir version alone, without path overrides, framework SDKs or plugins.

**Acceptance.** Run the consumer against the staged registry. After publication repeat with an empty cache against crates.io. Require matching package versions and checksums and successful execution on both supported compilers.
