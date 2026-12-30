# G0-IR specifications

These documents define the public behavior for G0-IR producers, consumers
and extensions. Requirements and architecture records link to these contracts
and the acceptance evidence in [verification](../verification/README.md).

| Contract | Scope |
| --- | --- |
| [Graph](graph.md) | Data model, validation, execution, optimization and memory planning |
| [Operations](operations.md) | Opset 1–5 operation semantics and numerical profiles |
| [JSON](../../crates/g0-ir/spec/g0-ir-json.md) | Interchange, canonical serialization, specialization and version upgrades |
| [Weights](weights.md) | `.girw` v2 binary layout and packed weights |
| [CLI](cli.md) | Commands, options, streams and visualization exports |
| [Plugin protocol](plugin-protocol.md) | Frontend and backend process interfaces, capability profiles and Rust backend API |
| [Conformance](conformance.md) | Corpus verdicts, typed comparisons and cross-framework conversion |
| [Versioning](versioning.md) | Versioned surfaces and Rust API stability |

Runtime extensions: [runtime-variable tensor shapes](runtime-shapes.md) (version 1) [Scan program](scan-program.md) (version 2) and [region program](region-program.md) with If and While (version 3).

Machine-readable schemas ship with the Rust crate: [graph JSON](../../crates/g0-ir/spec/g0-ir-json.schema.json)
and [capabilities](../../crates/g0-ir/spec/capabilities.schema.json).
For usage examples see the [guides](../README.md#user-guides).
