# Backend development

Implement a backend for a new target by advertising its capabilities, preparing the graph, and emitting target-specific code. Follow the [plugin protocol](../specifications/plugin-protocol.md) and the [Rust and Python plugin examples](../../plugins/README.md).

## Build your first plugin

Follow the [complete Rust example](../../plugins/README.md#option-a-writing-a-backend-plugin-in-rust) or
[Python example](../../plugins/README.md#option-b-writing-a-backend-plugin-in-python--any-language).
Use the [quickstart graph](quickstart.md) to check discovery, capability output
and both optimized and unoptimized invocation.

## Defining capabilities

```rust
use g0_ir::{Capabilities, DType, Operation, OperationLimits, ProfileRule};

let capabilities = Capabilities::new("mybackend")
    .with_opset_versions([1, 2, 3])
    .with_operations([Operation::Input, Operation::Constant, Operation::MatMul, Operation::Softmax])
    .with_dtypes([DType::Float32])
    .with_limits(Operation::Softmax, OperationLimits::new().with_rule(ProfileRule::LastAxis));
```

## Test Helper (`g0_ir::conformance`)

`g0_ir::conformance` reads the corpus and checks points 1, 2 and 4 of the [conformance contract](../specifications/conformance.md#contract); a plugin's `tests/` pins point 3:

```rust
use g0_ir::conformance::{self, Corpus, Verdict};

let corpus = Corpus::load(corpus_directory())?;
let reports = corpus.check_backend(&MyBackend)?; // or check_profile(&capabilities)
let rejected: Vec<_> = reports
    .iter()
    .filter(|report| report.verdict != Verdict::Accepted)
    .map(|report| report.name.as_str())
    .collect();
assert_eq!(rejected, ["unsupported_float64"]);
for name in conformance::accepted(&reports) {
    let case = corpus.case(name).unwrap();
    let actual = run_on_my_target(&case.graph, &case.named_inputs());
    case.compare_typed("my_backend", &actual, 0.0)?;
}
# Ok::<(), Box<dyn std::error::Error>>(())
```

`check_backend` and `check_profile` return an error for an invalid rejection (point 2). A backend that resolves `.girw` weights itself (nm_lib) uses `check_profile`. Locate the corpus at `../../crates/g0-ir/tests/fixtures/conformance` from the plugin's `CARGO_MANIFEST_DIR`; under Bazel, add `data = ["//:conformance_corpus"]` to the `rust_test` and read `crates/g0-ir/tests/fixtures/conformance` when `TEST_SRCDIR` is set. The module is public for plugin tests and may change in any release.


Regenerate with `GIRW_UPDATE_CONFORMANCE=1 cargo test --test conformance_corpus corpus_matches_the_committed_files`,
review the fixture diff and rerun without the variable.

See the [conformance contract](../specifications/conformance.md#conformance-corpus).

## Plugin safety

G0-IR starts executable plugins as child processes with your user privileges
and inherited environment. The executable directory takes precedence over
`PATH`; a plugin can execute code even during `--capabilities`. A capability
profile describes compatibility and does not provide process isolation.

Install third-party plugins only from trusted sources, verify their release
or source revision, and build or inspect them before adding their directory to
`PATH`. Check which executable will be found (including the directory next to
`g0-ir`) before invoking it. Install only the required framework from its
locked environment. The Python importers can execute user-supplied model
scripts, so use scripts and models whose origin and behavior you trust.

`--weights` selects the directory for referenced input packages. G0-IR
validates package structure and checksums, and its own resolver joins relative
package names to that directory. Absolute paths and paths that traverse outside the directory can still be resolved. `--out` selects a destination for emitted files;
the Rust delivery helper checks relative paths before writing. External
plugins receive these paths as arguments and can access files independently.
Use dedicated input and output directories and run untrusted code only in an
appropriately isolated environment. Checksum validation detects corruption;
it provides no signature or provenance guarantee.
