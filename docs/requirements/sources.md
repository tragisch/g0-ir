# Source inventory

Start with the [product goals](product.md), [contract inventory](inventory.md)
and [operation inventory](operation-inventory.md).

Follow a requirement link to see which parts of each specification have
acceptance criteria. The [matrix](../verification/traceability.md) shows
the result for each claim.

| Domain | Product | Contract to review | Evidence to inspect | Requirements |
| --- | --- | --- | --- | --- |
| Framework conversion | PRD-005 | [TensorFlow](../../plugins/tensorflow/README.md), [PyTorch](../../plugins/pytorch/README.md), [conversion criteria](../specifications/conformance.md#pytorch-and-tensorflow-conversion-tests) | Python model comparisons and native SavedModel checks | [Conversion](conversion.md) |
| Graph visualization | PRD-003, PRD-005 | [DOT and VeX](../specifications/cli.md#dot-and-vex-visualization), [binary layout](https://github.com/tragisch/vex-format/tree/v0.1.0) | Export tests and native layout fixture | [Exports](exports.md) |
| Graph identity, topology, tensor types and ownership | PRD-001 | [IR design](../specifications/graph.md#data-model) and [validation](../specifications/graph.md#structural-validation) | Graph builder, validator and invalid fixtures | [Graph](graph.md) |
| Recurrent state | PRD-001, PRD-002 | [State pairs and depth](../../crates/g0-ir/spec/g0-ir-json.md#recurrent-state) and [observable values](../specifications/graph.md#observable-values) | State tests, executor and compiled Rust | [State](state.md) |
| Operations and numerical profiles | PRD-002 | [Opsets 1–5 and typing](../specifications/operations.md) and [conformance](../specifications/conformance.md#conformance-corpus) | Executor, emitter and corpus tests by dtype | [Operations](operations.md), [Reference](reference.md) |
| Interchange, versioning and specialization | PRD-003 | [JSON specification](../../crates/g0-ir/spec/g0-ir-json.md), [schema](../../crates/g0-ir/spec/g0-ir-json.schema.json) and [format history](../specifications/graph.md#versioning--json-format-v4) | [Fixtures](../../crates/g0-ir/tests/fixtures/spec), reader, writer and symbolic dimensions tests | [Json](json.md) |
| Rewrites and observable results | PRD-004 | [Optimization and handoff](../specifications/graph.md#optimization--backend-handoff) | Optimizer, layout and fusion tests | [Optimization](optimization.md) |
| Backend preparation and profiles | PRD-005 | [Backend contracts](../specifications/plugin-protocol.md#backends), [capabilities schema](../../crates/g0-ir/spec/capabilities.schema.json) and [profiles](../specifications/operations.md#execution--backend-profiles) | Backend contract and optimization tests | [Capabilities](capabilities.md) |
| Static allocation | PRD-006 | [Static memory planning](../specifications/graph.md#static-memory-planning) | Execution plan tests | [Memory](memory.md) |
| Packages, checksums and quantization | PRD-003 | [Weight packages](../specifications/weights.md), [data records](../../crates/g0-ir/spec/g0-ir-json.md#document) and [typing](../specifications/operations.md) | Weight package, external weight and precision tests | [Weights](weights.md) |
| Library, CLI and plugin interfaces | PRD-005 | [Extension protocols](../specifications/plugin-protocol.md), [plugins](../../plugins/README.md), [CLI](../specifications/cli.md) and public Rust API docs | External plugin, CLI and per-plugin contract tests | [Cli](cli.md), [Backends](backends.md), [Conformance](conformance.md), [Rust](rust.md) |
| Distribution and build | PRD-009 | [Package manifest](../../Cargo.toml), [build instructions](../native-tests.md) and [native tests](../native-tests.md) | Cargo package contents, dependency graph and [CI](../../.github/workflows/ci.yml) | [Release](release.md) |
| CubeCL backend | PRD-002, PRD-003, PRD-004, PRD-005, PRD-006, PRD-009 | [Release roadmap](../roadmap.md), [plugin protocol](../specifications/plugin-protocol.md), [conformance](../specifications/conformance.md) | [Native release and Mantra evidence](../../plugins/cubecl/verification/README.md) | [CUBECL](cubecl.md) |
| Core AI optimization (0.7 A) | PRD-002, PRD-005, PRD-006, PRD-009 | [Core AI plugin](../../plugins/coreai/README.md), [implementation plan](../release-0.7-coreai.md), [design](../architecture/backends.md#des-coreai-003-prepared-native-inference) | Existing emitter and Python corpus evidence, [native runtime and comparative measurements](../../plugins/coreai/verification/README.md) | [COREAI](backends.md) |
| Burn frontend (0.9) | PRD-001, PRD-002, PRD-003, PRD-005, PRD-009 | [Burn plan](../plans/burn.md), [design records](../architecture/burn.md) | B0 to B5 implemented and verified on macOS ARM64; Linux run pending | [Burn](burn.md) |
| Backend preparation | PRD-002, PRD-006 | [Runtime shapes](../specifications/runtime-shapes.md), [design](../architecture/preparation.md) | [Native preparation and cache tests](../verification/backend-preparation.md) | [PREP](preparation.md) |
| Dynamic computation | PRD-001, PRD-002, PRD-005, PRD-006 | [Runtime shapes](../specifications/runtime-shapes.md), [design records](../architecture/dynamic-computation.md) | [Static regression evidence](../../benchmarks/results/dynamic-p0/README.md) and runtime tests | [Dynamic computation](dynamic-computation.md) |
| Planned complementary roadmap | PRD-001, PRD-002, PRD-005, PRD-006 | [Scope and roadmap](../guides/scope.md#current-limits-and-roadmap), [roadmap designs](../architecture/roadmap.md) | Pending implementation and acceptance tests | [Roadmap](roadmap.md) |
| ONNX interchange | PRD-002, PRD-003, PRD-005 | [ONNX plan](../plans/onnx-interchange.md), [design records](../architecture/onnx-interchange.md) | [Local profile evidence](../verification/onnx-dynamic-local.md), further control flow open | [ONNX](onnx-interchange.md) |

For wire behavior use the JSON specification together with its stated
document rules. JSON Schema expresses only part of those rules. For
operation semantics use the appropriate opset. Record disagreements
between prose, examples, schemas, fixtures and implementation as open
issues on the affected claim. A passing fixture establishes that example.

[Use cases](../guides/scope.md#application-domains), [examples](../../examples), the
[changelog](../CHANGELOG.md) and [benchmarks](../../benchmarks/RESULTS.md)
give context and regression candidates. Benchmark timing is informative, including absolute latency and normalized ratios. Functional and architectural claims use the linked acceptance tests.
