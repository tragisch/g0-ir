# G0-IR contract inventory

Use a permanent `PRD`, `REQ` or `DES` identifier to refer to a contract.
The [requirements guide](README.md) defines those records and the
[traceability matrix](../verification/traceability.md) links them to
implementation and test evidence.

## Classification

- Normative contracts define supported behavior in the specifications and API.
- Derived requirements turn those contracts into observable acceptance criteria.
- Informative material includes examples, benchmark results and test reports.
- Planned features are tracked as [dynamic computation](dynamic-computation.md), [complementary roadmap](roadmap.md) and [ONNX interchange](onnx-interchange.md) requirements. These records have `Planned: true` and no implementation or acceptance evidence.

## Domains and public behavior

The goal column lists suffixes of [product goals](product.md).

| Domain | Goal | Contract and scope |
| --- | --- | --- |
| [GRA](graph.md) | 001 | Graph and value identity, names, ordered ports, metadata, producers, builder insertion and lookup |
| [VAL](graph.md) | 001, 002, 003, 005 | Reference bounds, ownership, DAG, arity, minimum opset, attributes, dtype, shape, constants and [diagnostics](diagnostics.md) |
| [TYP](graph.md) | 001 | Nine logical dtypes, scalar and static shapes, layout, names, storage and typed attributes |
| [OPS](operations.md) | 002 | [Operation signatures](../specifications/operations.md), including extensions, defaults and single tensor output |
| [NUM](reference.md) | 002 | Float32/64, MatMul and Conv2D accumulation, per-node nearest-even half rounding, integer wrapping, bool, casts, ties, NaN and infinity |
| [EXE](reference.md) | 002 | Named and positional binding, typed and float interfaces, borrowed inputs, output count, order, shapes, resolution and errors |
| [STA](state.md) | 001, 002, 003 | [State](state.md), port pairing, zero initialization, delay, retry, serialization and emitted steps |
| [MEM](memory.md) | 006 | [Memory](memory.md), prepared IDs, inclusive last use, retained outputs, typed reuse and payload budgets |
| [JSON](json.md) | 003 | Parsing, schema, document rules, validation, canonical bytes, finite numbers, escaping, metadata and v1–4. Template v4 identifiers, bindings, expressions, shapes, attributes, inline int64 and concrete output |
| [WGT](weights.md) | 003 | GIRW v2 little endian, v1 reading, offsets, 64-byte alignment, package paths, sizes, XXH64 index and blob checks |
| [QNT](weights.md) | 003 | Legacy metadata and linear symmetric/affine scales, zero points, tensor/channel/block granularity, signed and unsigned 4/8-bit storage |
| [OPT](optimization.md) | 004 | Dead work, finite folding, identity removal, layout propagation, opt-in mask fusion, pass options and reports |
| [CAP](capabilities.md) | 005 | Profile v1, supported versions, operations, role restrictions, dtype promotion, constants, outputs, limits and diagnostics |
| [RUST](rust.md) | 002, 005 | Standalone compilation, specialized kernels, embedded weights, result tuples, state, optimization switches and bit parity |
| [CLI](cli.md) | 005 | Commands, help, invocation, graph diagnostics, streams, output directories, process status and options below |
| [PLG](cli.md) | 005 | Frontend import, backend discovery, profile handshake, canonical stdin, forwarding, output files, rejection and exit status |
| [CONF](conformance.md) | 005 | [Corpus contract](../specifications/conformance.md#contract), verdict per graph, pinned split, typed shape/order and numerical comparison |
| [COREAI](backends.md) | 005 | [Core AI](../../plugins/coreai/README.md), opsets 1–3, single output, float and selector roles, external f32, authoring |
| [TORCH](backends.md) | 005 | [PyTorch](../../plugins/pytorch/README.md), ATen mapping, builtins and scripts, symbolic export, weight threshold, parameter/buffer roles |
| [NMLIB](backends.md) | 005 | [nm_lib](../../plugins/nm_lib/README.md), committed profile, prepared JSON, optional C session and model directory |
| [TF](backends.md) | 005 | [TensorFlow](../../plugins/tensorflow/README.md), module, parameter roles, weights, [import and SavedModel](conversion.md) |
| [XFW](conversion.md) | 005 | PyTorch and TensorFlow conversion through G0-IR |
| [BLD](release.md) | 009 | Bazel pin, registered Rust, generated Rust compiler, native tests, Cargo inventory, isolated optional SDKs and tools |
| [REL](release.md) | 009 | Stable API surface, package contents, minimum compiler and approved first-party crates |
| [DYN](dynamic-computation.md) | 001, 002, 005, 006 | P0 static compatibility, runtime shapes and forward Scan, plus planned structured control flow, state, RNG, training and graph dynamics |
| [ROAD](roadmap.md) | 001, 002, 005, 006 | Planned complementary profiles, numerical operations, quantized kernels, streaming and GPU compute |
| [ONNX](onnx-interchange.md) | 002, 003, 005 | Planned ONNX import/export, profiles, dynamic shapes and structured control flow |
| [DOT](exports.md) | 005 | Directed graph, typed edges and output markers |
| [VEX](exports.md) | 003, 005 | Editable VeX v2 document, layer placement and metadata |

## References

- [Public specification and source map](sources.md)
- [Operation builders and corpus coverage](operation-inventory.md)
- [Public error variants and diagnostics](error-inventory.md)
- [Compatibility and protocol boundaries](../verification/compatibility.md)
- [Rust API stability](../specifications/versioning.md#versioning--stability)
- [First-party distribution approvals](release.md#req-rel-005-approved-first-party-crates)

The public `kernels`, `halfprec`, `emitters` and `conformance` modules are
implementation or test surfaces. Their observable effects are covered by
NUM, RUST, CLI and CONF. Use the documented stable API for applications.
