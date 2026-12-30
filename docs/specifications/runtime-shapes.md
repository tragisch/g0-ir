# Runtime-variable tensor shapes — version 1 contract

This contract defines the next Dynamik-P1 stage and ONNX-P2 dependency.
The static `Graph`, JSON v1–4 reader/writer, and static executor keep their
existing contracts. The new runtime model is opt-in.

## Representation

A runtime document uses `runtime_version: 1` and a `graph` member containing
an otherwise JSON-v4 graph. Its tensor shape arrays have fixed rank, with
three distinct dimension forms:

- A non-negative integer is fixed, including zero.
- A string is a declared symbol or an expression in the existing dimension
  expression grammar (integer and named factors, `*`, `+`, `-`).
- `null` is an unknown extent, independent at each input occurrence. At an
  intermediate or output it is resolved by the operation shape rule.

`dimensions` at the envelope level declares each symbol with an optional
non-negative inclusive minimum and maximum. A symbol must occur directly
in an input dimension or be declared in `anonymous_sources` with an input
value ID and axis identifying a `null` dimension. The latter is an internal
binding for shape computation and preserves the unknown public extent. Expressions
in other input dimensions are constraints checked after binding direct
symbols. Symbols preserve equality across inputs. External format names
are mapped explicitly to internal identifiers and are never parsed as
arithmetic automatically. The ONNX plugin records their original spelling in
`onnx_symbol_names` (internal identifier to ONNX name).

The runtime document retains node topology, value identity, types and ordered
ports. Dynamic integer-array attributes and shape-derived inline int64
constants use the same expression grammar as static templates; their values
are specialized only when the runtime plan is prepared. The first profile
covers the existing static tensor operations needed by the ONNX target
models, plus explicit shape computation from input dimensions. Data-dependent
output cardinality, unknown rank, and control-flow regions are outside v1.
The [Scan program](scan-program.md) defines the first separate region contract.

Runtime Reshape may specify `reshape_mode` as `copy_zero` (zero copies the
input extent at that axis) or `literal_zero` (zero is literal). Both modes
allow a single inferred extent `-1` when uniquely resolvable. Without
`reshape_mode`, the existing concrete target semantics apply.

## Templates

A load-time template (JSON v4 with a `dimensions` list) converts into a
runtime version 1 envelope: its graph stays unchanged, each declared name
becomes a symbol without bounds, and the result is checked like any runtime
document. A declared name must occur directly in an input dimension; the
conversion reports a name that does not. Binding the envelope with concrete
input shapes gives the same graph as binding the template with `--dim`.

## Invocation and preparation

The caller supplies each input tensor with its concrete shape and existing
`TensorValue` payload. Bind symbols from all ordered input dimensions before
checking derived constraints. Check dtype, rank, extent bounds, element count
and byte count with checked arithmetic before any tensor kernel executes.
Report tensor name or value ID and axis for binding errors.

A loaded model owns immutable topology and symbolic descriptors. A session
prepares concrete descriptors and shape attributes for a new binding, checks
all operation shape relations, and passes concrete sizes to existing kernels.
Reuse the topological schedule; compatible invocations do not parse the
serialized model or build its node topology again. A finite, session-local
cache of concrete execution plans reuses compatible bindings. The session
retains at most eight plans and evicts the least recently used plan.
Constants and stored state preserve their typed semantics. KV cache
is an explicit input and output tensor; request batching, padding, masking and
iteration remain host responsibilities in this stage.

## ONNX interchange

ONNX numeric dimensions, opaque `dim_param` names and absent dimension values
map to fixed, symbolic and unknown extents respectively. Symbol spelling may
be preserved through an explicit name map, never by interpreting it as an
expression. Export must emit shape computations for expression dependencies
where operation semantics require them. A metadata string alone cannot
encode arithmetic. Shape-vector computations from `Shape`, `Gather`, `Concat`
and integer shape arithmetic may be specialized when proven to depend only
on invocation dimensions and constants. Runtime data-dependent shape values
require a later capability or an explicit rejection. A statically resolvable
`Reshape` target must account for the selected ONNX opset zero and inferred
extent semantics before emitting the concrete static shape.

Legacy backends continue to receive concrete graph JSON only. A backend
without runtime-shape capability rejects the runtime envelope with an explicit
diagnostic; specialization remains available as a separate user operation.
Backend profiles opt in through `g0_ir.runtime_versions: [1]`. The CLI
accepts concrete input sizes through repeated `--shape name=extent,...`
arguments with `run`, `check` and `json`.

The acceptance criteria are
`REQ-DYN-005`–`REQ-DYN-007` and `REQ-ONNX-006`–`REQ-ONNX-007`; the static
snapshot and per-platform benchmark gate `REQ-DYN-001`–`REQ-DYN-004` applies
at the end of each implementation stage.
