# G0-IR JSON

This is the public interchange format between G0-IR frontends and backends.
A frontend in any language that writes a conforming document can use every
G0-IR backend; a backend that reads one can take graphs from every frontend.
The key words MUST, MUST NOT, SHOULD and MAY are used as in RFC 2119.

The format described here is `format_version` 4. Operation semantics are
defined per `opset_version` in `docs/specifications/operations.md` in the complete source release; the
data model and structural validation in `docs/specifications/graph.md` in the complete source release.

Machine-readable parts:

- [`g0-ir-json.schema.json`](g0-ir-json.schema.json): JSON Schema (draft
  2020-12) for the document structure;
- [`capabilities.schema.json`](capabilities.schema.json): JSON Schema for
  backend capability profiles (see `docs/specifications/plugin-protocol.md` in the complete source release);
- `tests/fixtures/spec/`: conformance fixtures (below).

## Document

A document is one JSON object (RFC 8259, UTF-8). Object member names MUST be unique within each object, after decoding escapes. Numbers are finite: `NaN`
and infinities are not JSON and cannot be written. Readers MUST accept
object members in any order. The order below applies to canonical writers.
Array order remains significant.

| Member           | Type                          | Meaning                                       |
| ---------------- | ----------------------------- | --------------------------------------------- |
| `format_version` | integer                       | `4`                                           |
| `opset_version`  | integer                       | opset whose operations and semantics apply    |
| `name`           | string                        | graph name                                    |
| `metadata`       | object of strings             | free-form graph metadata                      |
| `inputs`         | array of value IDs            | graph inputs, in call order                   |
| `outputs`        | array of value IDs            | graph outputs, in result order                |
| `state`          | array of state pairs          | optional; recurrent state ([below](#recurrent-state)) |
| `values`         | array of value records        | `values[i].id == i`                           |
| `nodes`          | array of node records         | `nodes[i].id == i`                            |
| `dimensions`     | array of strings              | templates only ([below](#templates-and-symbolic-dimensions)) |

A **value record** has `id`, `name` (string or `null`), `producer` (node ID or
`null`), `tensor` and `data`. A **tensor** has `dtype`, `shape` (array of
non-negative integers; `[]` is a scalar), `layout` (string or `null`),
`quantization` and `name` (string or `null`).

`dtype` is one of `float16`, `bfloat16`, `float32`, `float64`, `int8`,
`uint8`, `int32`, `int64`, `bool`.

`data` is `null` or one of:

- `{"kind": "inline", "storage_dtype": "float32", "values": [numbers]}` for
  `float32` tensors;
- `{"kind": "inline", "storage_dtype": "float64", "values": [numbers]}` for
  `float64` tensors;
- `{"kind": "inline", "storage_dtype": "int64", "values": [integers]}` for
  `int32` (values within the 32-bit range) and `int64` tensors;
- `{"kind": "inline", "storage_dtype": "bool", "values": [booleans]}` for
  `bool` tensors;
- `{"kind": "external", "package": "path.girw", "offset": n,
  "byte_length": n, "element_count": n, "storage_dtype": "..."}` for data in a
  `.girw` weight package (`docs/specifications/weights.md`);
  `storage_dtype` is one of `float16`, `bfloat16`, `float32`, `float64`,
  `int4`, `uint4`, `int8`, `uint8`. Relative package paths are resolved by the consumer against
  a directory it is given (the CLI's `--weights <dir>`).

Inline values are stored in row-major order. `quantization` is `null`,
`{"kind": "legacy", "value": "..."}` (preserved, interpreted by no backend),
or a linear quantization object:

```json
{"kind": "linear", "storage_dtype": "int8", "scheme": "symmetric",
 "granularity": {"kind": "per_channel", "axis": 1},
 "scales": [0.5, 0.25], "zero_points": null}
```

with `storage_dtype` one of `int4`, `uint4`, `int8`, `uint8`; `scheme`
`symmetric` or `affine`; `granularity` `{"kind": "per_tensor"}`,
`{"kind": "per_channel", "axis": n}` or
`{"kind": "per_block", "axis": n, "block_size": n}`; `zero_points` `null` or
integers in the 32-bit range.

A **node record** has `id`, `name` (string or `null`), `operation` (an
operation name of the opset), `inputs` and `outputs` (value IDs), `attributes`
and `metadata` (object of strings). An attribute value is a boolean, a string,
a number, or an array of numbers. A number written without fraction or
exponent is an integer (`1`); with one it is a float (`1.0`). An array is an
integer array if every element is an integer, otherwise a float array.

## Recurrent state

`state` is optional; writers omit it when it is empty. Each **state pair**
`{"input": i, "output": o}` says that `outputs[o]` is the next value of
`inputs[i]`: a stateful runner feeds the output of one step back as that
input of the next step, starting from zeros (`0`, `0.0`, `false`). `i` and
`o` are positions in `inputs` and `outputs`, not value IDs. The graph itself
stays acyclic, and a consumer that ignores `state` still runs it correctly as
a function of all its inputs.

A pair MAY carry `"depth": k`, an integer `k >= 1` (default `1`; writers
omit it when it is `1`). Then `inputs[i]` of step `t` is `outputs[o]` of
step `t - k`, and zeros for steps `1..=k`: the pair is a delay line of length
`k`. The runner keeps the last `k` outputs of the pair; the graph still has
one input for the pair, which receives the oldest of them. A reader rejects
a `depth` that is not an integer of at least `1` as a schema error.

```json
"state": [{"input": 1, "output": 0}, {"input": 2, "output": 1, "depth": 3}]
```

Structural validation additionally requires that both positions exist, that
the paired input and output have the same dtype and shape, that `depth` is at
least `1`, and that no input or output position is in two pairs.

## Templates and symbolic dimensions

A **template** is a document with a non-empty `dimensions` member, a list of
distinct names matching `[A-Za-z_][A-Za-z0-9_]*`. Wherever a template would
write an integer in

- a tensor `shape`,
- an integer-array attribute (for example `Reshape` `shape`), or
- the `values` of inline `int64` data,

it MAY write a **dimension expression** instead: a string of declared names
and non-negative integers joined by `*`, `+` and `-`, without parentheses and
without a leading sign (`"N"`, `"B*5"`, `"N+1"`, `"B*T-2"`); `*` binds tighter
than `+` and `-`.

A template is not a graph. A reader specializes it with a size for every
declared name: it replaces each expression by its value and removes
`dimensions`, then reads the result as an ordinary document. Shapes MUST NOT
evaluate to a negative size. A reader MUST reject a template whose names are
not all bound, a binding for an undeclared name, and an expression that uses
an undeclared name. In G0-IR, `json::from_json_with_dimensions` and the
CLI option `--dim <name>=<size>` specialize; `json::from_json` rejects
templates; `json::declared_dimensions` lists the names. Templates require
`format_version` 4.

## Document rules

Beyond the JSON Schema, a document MUST satisfy:

1. `values[i].id == i` and `nodes[i].id == i` for every index `i`;
2. every value ID in `inputs`, `outputs`, node `inputs`/`outputs`, and every
   node ID in `producer`, refers to an existing record;
3. every `operation` is defined in the document's `opset_version` (an
   operation introduced in opset 3 MUST NOT appear in an opset-2 document);
4. in opset 1, `MatMul` operands have rank 2 at most.

A reader MUST reject a document that breaks the schema or these rules
("schema" failures).

## Structural validation

A document that reads successfully describes a graph, which must also pass
structural validation (the structural validation section of `docs/specifications/graph.md`):
acyclic, each node owns its outputs, arity, dtypes, shapes and attributes per
the opset, inline data only on `Constant` outputs with matching element count
and dtype. Consumers MUST validate before executing or emitting code. Reading
and validation are separate stages so that tools can inspect invalid graphs.

## Versions

`format_version` versions the document layout, `opset_version` the operations
and their semantics. They change independently.

**Writers (frontends)**

- MUST write `format_version` and `opset_version`;
- SHOULD write format 4; MAY write formats 1 to 3, which G0-IR reads and
  upgrades (see the versioning section of `docs/specifications/graph.md`), but only
  format 4 is specified here;
- SHOULD set `opset_version` to the smallest opset that defines every
  operation used (the Rust builder does this), so that more backends accept
  the graph;
- MUST NOT write an `opset_version` or `format_version` that G0-IR has not
  defined.

**Readers (G0-IR and backends that read JSON)**

- MUST reject a `format_version` they do not read, and MUST NOT guess at a
  newer layout;
- MUST reject a graph whose `opset_version` they do not support, even when all
  of its operations exist in an older opset; a backend declares the opsets it
  supports in its capability profile;
- MUST reject unknown operation, dtype, data-kind and quantization names;
- MUST ignore object members this specification does not define. Canonical
  writers drop them, so a frontend MUST NOT rely on them surviving a round
  trip; graph and node `metadata` are the place for extra information.

**Compatibility promises**

- A new opset only adds operations or extends contracts so that every graph
  valid in opset `N` stays valid with the same meaning in opset `N + 1`.
  Changing the meaning of an existing operation needs a new operation name.
- A new `format_version` is introduced only for layout changes; G0-IR keeps
  reading all earlier versions and always writes the newest.
- Both version numbers are independent of the Rust crate's version.

Metadata keys SHOULD be namespaced with a reverse domain or project prefix
(`org.example.source`) unless they are documented by G0-IR. G0-IR itself
uses unprefixed keys only for values it documents.

## Canonical form

Canonical writers MUST follow the [document table](#document) for root
members. When present, `state` follows `outputs` and precedes `values`.
Writers omit `state` for stateless graphs.

`g0-ir json <file>` writes the canonical form, which is what G0-IR hands
to external backends and what the conformance fixtures use: one line without
insignificant whitespace;
record members in the order listed above; values and nodes ordered by ID;
`attributes` and `metadata` keys sorted by Unicode code point; strings with
`"`, `\`, `\n`, `\r`, `\t` escaped and other control characters as `\u00XX`;
floats in the shortest form that reads back to the same `float32` (inline
`float32` data) or `float64` (inline `float64` data and attributes), with
`.0` appended to integral floats.
`to_json -> from_json -> validate -> to_json` reproduces a canonical document
byte for byte.

## Conformance fixtures

`tests/fixtures/spec/` holds small documents for other implementations:

| Directory             | A conforming reader ...                                                |
| --------------------- | ---------------------------------------------------------------------- |
| `valid/`              | reads and validates each document; a canonical writer reproduces it byte for byte (each file ends with a newline) |
| `invalid/parse/`      | rejects it as malformed JSON                                           |
| `invalid/schema/`     | parses the JSON but rejects it under the schema or the document rules  |
| `invalid/validation/` | reads the document, but structural validation fails                    |

`tests/spec_conformance.rs` runs G0-IR against them. The JSON Schema accepts
every `valid/` and `invalid/validation/` document; of the `invalid/schema/`
documents it rejects those whose failure it can express (not ID contiguity,
references, or opset availability).
