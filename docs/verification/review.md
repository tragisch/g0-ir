# Contract and design review

The [requirements matrix](traceability.md) links the product goals, active
requirements, design records, implementations and acceptance tests.
Review the assertions against the individual acceptance criterion when
changing a contract. The [source inventory](../requirements/sources.md)
identifies its normative source.

## Evidence boundaries

| Area | Verification limit |
| --- | --- |
| Graph and JSON | Schema checks cover document structure. Graph validation checks topology, references, types and semantics. |
| Operations and numerical execution | Corpus graphs sample concrete shapes and inputs. Shared numerical kernels require scalar or analytic oracles to expose common defects. |
| Optimization and memory | Test structural guards and output equivalence. Planned payload bytes exclude allocator costs, scratch space and peak process memory. |
| Weights | Checksums detect accidental corruption. Bounds, overlap and resolver failures have separate tests. |
| Backends and conversion | Profile acceptance, emitted code and runtime execution have distinct evidence. SDK-dependent tests require provisioned hosts. |
| DOT and VeX | Check identifiers, geometry and native layout bytes. Interactive editing is outside the export contract. |
| Distribution | Check the complete dependency graph and packaged consumers on both compilers. Public registry resolution requires its own post-publication run. |

See the [operation inventory](../requirements/operation-inventory.md),
[error inventory](../requirements/error-inventory.md), and
[compatibility record](compatibility.md) for individual contracts and tests.

## Architecture decisions

| Record | Decision and reason | Alternative and consequence |
| --- | --- | --- |
| ADR-001 | Keep feedback outside the graph DAG. Positions refer to ordered public ports, so topological rebuilding can renumber nodes while preserving delay history. See [state design](../architecture/state.md). | Encoding feedback as an ordinary edge would break acyclic scheduling. The runner must store and commit histories explicitly. |
| ADR-002 | Use separate wire, opset and profile versions so a layout upgrade can preserve operator meaning. See [JSON design](../architecture/json.md). | A single version would couple independent compatibility decisions. Readers must check all applicable versions. |
| ADR-003 | Share numerical kernels with generated Rust and verify critical cases with scalar or analytic oracles. See [numerical design](../architecture/reference.md). | Two independent production implementations would duplicate arithmetic. Executor agreement alone cannot expose a shared defect. |
| ADR-004 | Separate preparation, profile checking, emission and execution. This localizes unsupported operations and keeps unavailable runtimes visible. See [conformance design](../architecture/conformance.md). | Treating emission as execution would conceal skipped framework comparisons. Record each stage independently. |
| ADR-005 | Approve first-party crates by purpose, location and tests. See [distribution design](../architecture/release.md). | A zero-crate rule would force a reusable writer into the core. Verify the complete normal dependency closure and both packaged compilers. |
