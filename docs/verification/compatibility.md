# Compatibility and migration evidence

Use the [versioning rules](../../crates/g0-ir/spec/g0-ir-json.md#versions) and
[stability contract](../specifications/versioning.md#versioning--stability) when preparing
a release. The current supported boundaries are independent.

| Boundary | Supported transition | Test evidence |
| --- | --- | --- |
| JSON formats 1–3 | Read and upgrade to canonical v4; retain legacy quantization descriptors | [REQ-JSON-005/010](../requirements/json.md), historical fixtures in [tests](../../crates/g0-ir/tests/simple_graphs.rs) |
| Opsets 1–5 | Keep results when raising an earlier valid graph to a later opset; reject unknown opsets | [REQ-JSON-010](../requirements/json.md#req-json-010-independent-version-axes), [corpus transition test](../../crates/g0-ir/tests/conformance_corpus.rs) |
| Profile version 1 | Preserve omitted-key defaults, including opsets 1–4 and pre-float64 storage; explicit declarations opt into new support | [REQ-CAP-002/003](../requirements/capabilities.md), [profile tests](../../crates/g0-ir/tests/backend_contract.rs) |
| GIRW v1 → v2 | Continue reading unaligned v1 packages without checksums; new writers emit aligned v2 with checksums | [REQ-WGT-002](../requirements/weights.md#req-wgt-002-legacy-package-reading), [legacy consumer test](../../crates/g0-ir/tests/weight_package_checksum.rs) |
| Plugin protocol | Version 1 handshake, canonical format 4 and explicit capabilities | [REQ-PLG-002/003](../requirements/cli.md), [external plugin tests](../../crates/g0-ir/tests/external_plugins.rs) |
| Rust API | Current 0.x crate; follow builders and wildcard matching for non-exhaustive types | [REQ-REL-001](../requirements/release.md#req-rel-001-packaged-public-api), [independent consumer](../../tools/release/consumer.rs) |

The v1 MLP fixture contains unresolved constants; the v2/v3 constant fixtures
preserve legacy quantization metadata without claiming executable linear
parameters. Their graph round trips are checked independently of execution.
The typed corpus checks semantics at each later opset, including recurrent
steps. A legacy package is also executed directly through the resolver.

The [changelog](../CHANGELOG.md) documents intentional 0.x API changes
including non-exhaustive types, generic kernel functions and the updated
opset registry. Old source using affected APIs may require adaptation.
Unsupported future layouts, profile versions and opsets are rejected.
