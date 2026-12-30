# G0-IR contract inventory

Use a permanent `PRD`, `REQ` or `DES` identifier to refer to a contract.
The [requirements guide](README.md) defines those records and the
[traceability matrix](../verification/traceability.md) links them to
implementation and test evidence.

## Classification

- Normative contracts define supported behavior in the specifications and API.
- Derived requirements turn those contracts into observable acceptance criteria.
- Informative material includes examples, benchmark results and test reports.
- Individual records marked `Planned: true` identify open work. The [release roadmap](../roadmap.md) distinguishes delivered subsets and proposed extensions.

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
| [COREAI](backends.md) | 002, 005, 006, 009 | [Core AI](../../plugins/coreai/README.md), opsets 1–3, single output, float and selector roles, external f32, authoring, optional native inference, prepared sessions, specialization, runtime graphs with dynamic dimensions and [verification](../../plugins/coreai/verification/README.md). |
| [TORCH](backends.md) | 005 | [PyTorch](../../plugins/pytorch/README.md), ATen mapping, builtins and scripts, symbolic export, weight threshold, parameter/buffer roles |
| [NMLIB](backends.md) | 005 | [nm_lib](../../plugins/nm_lib/README.md), committed profile, prepared JSON, optional C session and model directory |
| [TF](backends.md) | 005 | [TensorFlow](../../plugins/tensorflow/README.md), module, parameter roles, weights, [import and SavedModel](conversion.md) |
| [XFW](conversion.md) | 005 | PyTorch and TensorFlow conversion through G0-IR |
| [BLD](release.md) | 009 | Bazel pin, registered Rust, generated Rust compiler, native tests, Cargo inventory, isolated optional SDKs and tools |
| [REL](release.md) | 009 | Stable API surface, package contents, minimum compiler and approved first-party crates |
| [CUBECL](cubecl.md) | 002, 003, 004, 005, 006, 009 | Optional Metal backend, verified contracts 001–013 including the transformer operations, runtime session 014–015, runtime-size kernels 016, runtime graphs in plugin and runner 017, dynamic transformer from ONNX and PyTorch 018, Scan programs and Tanh 019–020, concrete graph lowering, weight/session lifetime, fusion, conformance and deployment |
| [BURN](burn.md) | 001, 002, 003, 005, 009 | Burn capture frontend, operation profile, parameter identity, weights and cross-backend predictions |
| [PREP](preparation.md) | 002, 006 | Planned concrete runtime preparation, cache reuse and recovery |
| [DYN](dynamic-computation.md) | 001, 002, 005, 006 | Static protection, runtime shapes, bounded Scan, typed If and While regions on the reference executor (008, 017) and runtime conversion of framework templates (019). Region backends, state, RNG and training remain planned |
| [ROAD](roadmap.md) | 001, 002, 005, 006 | Planned complementary profiles, numerical operations, quantized kernels, streaming and GPU compute |
| [ONNX](onnx-interchange.md) | 002, 003, 005 | ONNX import/export, runtime shapes and forward Scan. Further control flow remains planned |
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
