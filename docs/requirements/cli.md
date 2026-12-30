+++
product_id: "G0-IR",
+++

# Command line and plugins

# `REQ-CLI-001`: Command discovery and process status

- **Parents:** ["PRD-005"]
- **Design:** "DES-CLI-001"
- **Source:** "crates/g0-ir/src/cli/mod.rs / run_args and docs/specifications/plugin-protocol.md / Backends"
- **Method:** "Integration"
- **Replaces:** ["REQ-CLI-006"]

## REQ-CLI-001: Help and process status

Command output and diagnostics use separate streams.

**Acceptance.** Compare all help aliases. Require status zero for check with only its success line and status one with empty stdout for missing arguments and invalid commands.

## REQ-CLI-006: Backend registry

Registered backends may supplement or replace built-ins.

**Acceptance.** Check the built-in name, custom help, profile and replacement output and verify the default Rust backend still works independently.

# `REQ-CLI-002`: Graph command options and diagnostics

- **Parents:** ["PRD-005"]
- **Design:** "DES-CLI-001"
- **Source:** "crates/g0-ir/src/cli/mod.rs / run_args"
- **Method:** "Integration"
- **Replaces:** ["REQ-CLI-003"]

## REQ-CLI-002: Graph commands

CLI inspection and generation must agree with the corresponding library operations.

**Acceptance.** Compare canonical JSON, DOT, optimization and Rust profile output. Check that the Rust source retains dead work only with --no-optimize.

## REQ-CLI-003: Options and diagnostics

Reject ambiguous singleton options, missing values and options for other commands.

**Acceptance.** Reject repeated weights, output, optimization and dimension settings, incomplete flags, misplaced input and backend arguments. Identify command, path and JSON failure category.

# `REQ-CLI-004`: Typed execution

- **Parents:** ["PRD-005"]
- **Design:** "DES-CLI-001"
- **Source:** "crates/g0-ir/src/cli/reference.rs / run_reference_executor"
- **Method:** "Integration"

Dimension binding and repeated input options must reach the reference executor.

**Acceptance.** Bind a shape and supply int32 and boolean vectors by name and ID. Check default double zeros, ordered result lines and rejection of overflow, invalid booleans, unknown names and wrong lengths.

# `REQ-CLI-005`: Weight commands

- **Parents:** ["PRD-005"]
- **Design:** "DES-CLI-001"
- **Source:** "crates/g0-ir/src/cli/output.rs / format_weight_package"
- **Method:** "Integration"

Inspection and execution must honor package references and report corruption.

**Acceptance.** Inspect one float32 entry, execute it relative to the graph and reject a broken package during inspection and execution with a supplied weights directory.

# `REQ-PLG-001`: Frontend import

- **Parents:** ["PRD-005"]
- **Design:** "DES-PLG-001"
- **Source:** "crates/g0-ir/src/cli/transport.rs / run_frontend"
- **Method:** "Integration"

Protocol v1 imports must preserve symbolic templates and canonicalize validated concrete graphs.

**Acceptance.** Discover the import executable, pass a source argument, compare concrete bytes and template text and reject an unknown operation and inconsistent shape.

# `REQ-PLG-002`: Plugin negotiation and canonical handoff

- **Parents:** ["PRD-005"]
- **Design:** "DES-PLG-001"
- **Source:** "docs/specifications/plugin-protocol.md / External Backend Protocol"
- **Method:** "Integration"
- **Replaces:** ["REQ-PLG-003"]

## REQ-PLG-002: Profile handshake

Only a successful profile query accepting format four and the prepared graph permits emission.

**Acceptance.** Require no emit calls for missing operation support, a v3-only reader, malformed profile, invalid UTF-8 and a failed query.

## REQ-PLG-003: Canonical handoff

The child must receive the selected graph on stdin and backend options in order.

**Acceptance.** Compare optimized and original bytes. Verify protocol, weights, output, forwarding and no-optimize flags. Admit an unsupported dead operation only after removal and validate referenced packages, preserve supported external storage and quantization, and inline only unsupported storage before checking support.

# `REQ-PLG-004`: Child failures

- **Parents:** ["PRD-005"]
- **Design:** "DES-PLG-001"
- **Source:** "docs/specifications/plugin-protocol.md / External Backend Protocol"
- **Method:** "Integration"

Missing executables and failed children must fail the CLI without emitting a result.

**Acceptance.** Check missing frontend and backend names. Preserve child diagnostics and report statuses five and seven with CLI exit one.

# `REQ-PLG-005`: Dual invocation

- **Parents:** ["PRD-005"]
- **Design:** "DES-PLG-001"
- **Source:** "crates/g0-ir/src/plugin.rs / serve"
- **Method:** "Integration"

A Rust plugin must support the versioned protocol and its own standalone CLI.

**Acceptance.** Compare the example chart in both modes, check capabilities without consuming input, reject protocol two and invalid graph JSON. Pass runtime version 1 envelopes unchanged only to backends that advertise them, after the operation and dtype check; reject them elsewhere and reject runtime version 2.

# `REQ-PLG-006`: Output confinement

- **Parents:** ["PRD-005"]
- **Design:** "DES-PLG-003"
- **Source:** "docs/specifications/plugin-protocol.md / Backends"
- **Method:** "Integration"

Text goes to stdout. File output requires a destination and paths confined to that directory.

**Acceptance.** Verify nested files, arguments and listing. Reject empty, absolute, parent and redirected paths before any writes. Accept a symlink resolving inside the directory.
