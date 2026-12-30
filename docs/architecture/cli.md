+++
product_id: "G0-IR",
+++

# Command line and plugins

# `DES-CLI-001`: Command dispatch and reference invocation

- **Manual Verification:** true
- **Source:** "crates/g0-ir/src/cli/mod.rs / run_args and crates/g0-ir/src/cli/reference.rs / run_reference_executor"
- **Replaces:** ["DES-CLI-002"]

## DES-CLI-001: Command dispatch

Resolve built-in and registered names first. Parse G0-IR flags up to the forwarding separator and specialize dimensions before dispatch. Return text on success or a diagnostic on failure. The binary selects the stream and status.

## DES-CLI-002: Reference invocation

Create typed zero inputs in graph order, apply explicit overrides by name or ID and render each output with dtype and shape. Resolve packages relative to the document unless a directory is supplied.

# `DES-PLG-001`: Plugin process protocol and Rust entry point

- **Manual Verification:** true
- **Source:** "docs/specifications/plugin-protocol.md / External Backend Protocol and crates/g0-ir/src/plugin.rs / serve"
- **Replaces:** ["DES-PLG-002"]

## DES-PLG-001: Plugin processes

Look for a g0-ir- executable with a distinct import- prefix for frontends. Set protocol version one and inherit diagnostics. Query the backend profile before sending canonical JSON. Read stdout while a writer thread feeds stdin. Forward templates without concretizing their dimensions. A Rust backend receives a runtime version 1 envelope through `Backend::emit_runtime` only if its profile advertises that version and `Capabilities::check_runtime` accepts the model; other backends reject it.

## DES-PLG-002: Rust plugin entry point

Select the standalone registry when the protocol variable is absent. Otherwise verify its version, answer capability requests without reading stdin and use the registered backend for emission.

# `DES-PLG-003`: File delivery

- **Manual Verification:** true
- **Source:** "docs/specifications/plugin-protocol.md / Backends"

Check every relative file path before writing the first file. Reject links resolving outside the requested root or to an unresolved destination. This preflight assumes the directory tree remains stable during delivery.
