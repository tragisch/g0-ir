# G0-IR documentation

## User guides

- [Why G0-IR?](guides/introduction.md) — use cases and terminology
- [Release status](../README.md#release-status) and [installation](guides/installation.md) — availability, CLI, frontends and backends
- [Your first model](guides/quickstart.md) — complete JSON and expected results
- [CLI and visualization](guides/cli.md) and [Rust API](guides/rust-api.md)
- [Frontend development](guides/frontends.md), [backend development](guides/backends.md) and [plugin examples](../plugins/README.md)
- [Backend capability matrix](guides/capabilities.md) and [current scope](guides/scope.md)
- [Troubleshooting](guides/troubleshooting.md) and [compatibility and migration](verification/compatibility.md)

## Specifications

The [specification index](specifications/README.md) defines the public contracts
for graph semantics, operations, interchange, weights, CLI, plugin protocol
and conformance. Use it when implementing a G0-IR producer or consumer.

## Development and verification

- [Product goals](requirements/product.md), [requirements](requirements/inventory.md) and [source map](requirements/sources.md)
- [Architecture records](architecture/) and [requirements authoring](requirements/README.md)
- [Release roadmap](roadmap.md), [Backend preparation](verification/backend-preparation.md), [0.7 A Core AI optimization](release-0.7-coreai.md), [CubeCL architecture](architecture/cubecl.md) · [verification](../plugins/cubecl/verification/README.md)
- [Dynamic computation contracts](requirements/dynamic-computation.md), [ONNX interchange plan](plans/onnx-interchange.md), [CubeCL transformer plan](plans/cubecl-transformer.md), [CubeCL dynamic execution plan](plans/cubecl-dynamic.md) and [Burn frontend plan](plans/burn.md)
- [Verification](verification/README.md), [traceability matrix](verification/traceability.md), [backend conformance evidence](verification/backend-conformance.md) and [release candidate procedure](verification/release-candidate.md)
- [Native tests](native-tests.md), [developer benchmark runner](../benchmarks/README.md), [contributing](../.github/CONTRIBUTING.md) and [security policy](../.github/SECURITY.md)

Guides teach workflows. Specifications define the observable contracts.
Requirements select independently verifiable claims with stable IDs and
acceptance criteria, architecture records explain implementation decisions,
and verification records evidence for those claims. Update the specification
first when a contract changes, then its requirements, tests and guide examples.
