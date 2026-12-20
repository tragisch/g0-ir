# Graph model and execution contract

Normative contract for the G0-IR data model, structural validation, optimization and execution.
- Operation semantics: [`operations.md`](operations.md)
- JSON & capability schema spec: [`spec/g0-ir-json.md`](../../crates/g0-ir/spec/g0-ir-json.md)
- Plugin & backend interfaces: [plugin protocol](plugin-protocol.md)

## Data Model

- **Graph**: values, operation nodes, ordered `inputs` and `outputs` (value IDs), `opset_version` (1–5), string `metadata`, and optional recurrent `state`. Dependencies form a DAG.
- **State** records feedback between runs. See [recurrent state](#recurrent-state) below.
- **Templates**: JSON documents may declare symbolic `dimensions` (`N`, `B*5` in shapes, integer-array attributes and inline int64 values). They are specialized to a concrete graph when read (`json::from_json_with_dimensions`, CLI `--dim N=8`); every stage after reading sees static shapes.
- **Value**: `TensorType` (`dtype`, static `shape`, optional `layout`, optional `quantization`, optional `name`), optional `producer` node ID, and optional constant `data`.
- **DTypes**: `float16`, `bfloat16`, `float32`, `float64`, `int8`, `uint8`, `int32`, `int64`, `bool`.
- **Node**: `operation`, `inputs` (value IDs), `outputs` (single value ID in opsets 1–5), typed `attributes` (`int`, `float`, `bool`, `string`, `int[]`, `float[]`), optional `name`, and `metadata`.
- **Constant Data**:
  - Inline: `float32`, `float64`, `int64` (for `int32`/`int64` tensors), or `bool`.
  - External: `ExternalTensorData` (`package`, `offset`, `byte_length`, `element_count`, `storage_dtype`) referencing a `.girw` package.
- **Quantization**: `LinearQuantization` keeps logical dtype (`float16`, `bfloat16`, `float32`) separate from physical storage (`int4`, `uint4`, `int8`, `uint8`), recording `scheme` (`symmetric` or `affine`), `granularity` (`per_tensor`, `per_channel { axis }`, or `per_block { axis, block_size }`), `scales`, and optional `zero_points`. Quantized constants require external `.girw` storage.

## Recurrent state

A `StatePair { input, output, depth }` references positions in the ordered
input and output lists. Its depth `k >= 1` defaults to one. The input of
step `t` receives the output of step `t - k`, or zeros during the first
`k` steps. A depth-one pair feeds the next step. For greater depths, the
runner keeps the last `k` outputs in a ring buffer and feeds the oldest
one into the same graph input.

Build pairs with `Graph::add_state` or `Graph::add_state_with_depth`.

- The reference executor initializes zeros with `ReferenceExecutor::initial_state`
  and runs each step with `execute_step`. `ExecutorState::values` holds
  each pair's next input and `ExecutorState::pending` the remaining `k - 1` outputs.
- The Rust backend emits `{Name}State` and `step_{name}` next to `run_{name}`,
  with results bit-identical to the executor. For depth greater than one it
  includes the ring buffer `{input}_delay` and cursor `{input}_delay_next`.

A consumer may ignore state and evaluate the graph as a function of all
its inputs. Depth determines only what a stateful runner feeds back.
See the [JSON representation](../../crates/g0-ir/spec/g0-ir-json.md#recurrent-state)
and [state design](../architecture/state.md).

## Structural Validation

`graph.validate()` (and `graph.validate_with_resolver(resolver)`) enforces:
- Every referenced value ID and producer node ID exists;
- Each node owns its declared output value;
- The value-flow graph is acyclic;
- Operation arity, dtypes, shapes, and attributes match the active `opset_version`;
- No operation is used below the opset version that introduced it;
- Inline data appears only on `Constant` outputs, matches `element_count`, and fits the dtype (`float32`/`float64` finite, `int32` within `i32` range);
- External data appears only on `Constant` outputs with matching `element_count`, `byte_length`, and `storage_dtype`.
- Every state pair names an existing input and output position of equal dtype and shape, has `depth >= 1`, and no position is paired twice.

## Observable Values

Only a graph's inputs, its outputs and, between steps, its state are observable. Every other value (an *intermediate*: neither a graph input nor a graph output) exists only to define the outputs: a backend may fuse it into its consumers, overwrite its buffer, share a buffer between intermediates, recompute it, or never materialize it, as long as the outputs and the state are those the operations define (within the numerical tolerance a backend promises, see the conformance corpus in [conformance contract](conformance.md#conformance-corpus)). Graph inputs, including state inputs, are read-only during a run, and a graph output is not overwritten by a later node. A frontend that needs an intermediate value must make it a graph output.

G0-IR's own stages already use this freedom:
- `g0_ir::optimize` drops dead nodes, folds constant subgraphs, removes identity layout operations, rewrites layout chains and (with fusions) replaces mask-and-`Softmax` subgraphs by `MaskedSoftmax`, so intermediates of the input graph may not exist in the optimized one; inputs, outputs and state pairs keep their positions.
- The Rust emitter may move a temporary into its last reader when no other operand or graph output needs it. Inputs and constants stay borrowed. A virtual broadcast from `Expand` keeps its source live through the consuming matrix product. The reference executor releases buffers after their final reader and can move owned inputs through reshapes and unary operations.

## Static memory planning

`prepare` and `prepare_unoptimized` expose `ExecutionPlan::memory_plan()`. Index
`tensors` by `ValueId.0` on the **prepared** graph. Each lifetime gives inclusive
positions in `execution_order()`, with position `order.len()` reserved for returned
values. A slot becomes available after its last reader. The planner selects the
smallest free slot of the same dtype with enough capacity, then the lowest slot ID.

`temporary_bytes` sums slot capacities. `constant_bytes` counts decoded payloads.
`state_bytes` counts all delayed tensors including the next input. Half values occupy
four bytes and int32 values eight in the reference representation. Inputs and
constants have no temporary slot. Overflow is an error. Kernel scratch, allocator
metadata, input ownership and output copies are outside these budgets. These are
planning estimates. The executor and emitter use lifetime information directly and
still allocate buffers. No fixed arena or real-time guarantee is implied.

## Matrix products and convolution

The reference executor and generated Rust compute each `MatMul` and `Conv2D`
product in the operand precision and accumulate in float64, starting with the
bias for convolution. They round once to the output dtype after the sum.
See the [reference implementation design](../architecture/reference.md#kernel-implementation) for kernel execution and packing details.

## Optimization & Backend Handoff

`g0_ir::optimize` (and `optimize_with_options`) runs a conservative, non-mutating pass that validates the input graph and rebuilds a validated graph with canonical contiguous IDs:
1. Dead-node elimination;
2. Identity `Reshape` / `Transpose` removal and redundant `Expand` removal before broadcasting `MatMul`;
3. Constant folding of finite inline subgraphs (sharing `crates/g0-ir/src/kernels/` with `ReferenceExecutor`);
4. Layout chain rewriting: collapses chains of `Reshape`, `Squeeze`, `Unsqueeze`, `Transpose`, and `Slice` into at most one `Slice` and one `Transpose` per consumer, and pushes chains across row-wise ops (`MatMul` with constant weights, bias/scale, activations, `LayerNorm`) when element copies decrease;
5. Optional fusion (`OptimizationOptions::with_fusions`): fuses exported attention padding masks around `Softmax` into `MaskedSoftmax` (opset 4).

Standard pipeline:
```text
1. Structural validation
2. Generic optimization
3. Capability check (Capabilities::check)
4. Backend lowering / execution
```

## Versioning & JSON Format v4

- `format_version` (current: `4`) versions JSON structure; readers accept v1–v4 and upgrade to v4 on output.
- `opset_version` (current: `1`–`5`) versions operations:
  - **Opset 1**: 10 core operations (`Input`, `Constant`, `Add`, 2D `MatMul`, `ReLU`, `Sigmoid`, `Tanh`, `Softmax`, `Reshape`, `Transpose`).
  - **Opset 2**: batched `MatMul`, elementwise arithmetic/activations, reductions, shape/indexing ops, 2D CNN/pooling, and normalization (`BatchNorm2D`, `LayerNorm`, `RMSNorm`).
  - **Opset 3**: comparisons, logical ops, `Cast`, `Range`, `Erf`, `Log`.
  - **Opset 4**: `MaskedSoftmax`.
  - **Opset 5**: `Abs`, `Sin`, `Cos`, `Pow`, `Min`, `Max`, `Clip`, `ReduceMin`, `ArgMax`.

Root JSON v4 layout:
```json
{
  "format_version": 4,
  "opset_version": 2,
  "name": "example",
  "metadata": {},
  "inputs": [0],
  "outputs": [1],
  "values": [...],
  "nodes": [...]
}
```
Round-trip invariant: `to_json -> from_json -> validate -> to_json` is byte-identical.

## Weight packages

See the [weight package specification](weights.md#girw-weight-packages-v2).

## 16-Bit Float Execution & Conformance Corpus

- `ReferenceExecutor` emulates `float16` and `bfloat16` by widening inputs/weights to `f32` and rounding every node output to nearest-even (`crates/g0-ir/src/halfprec.rs`).
- `crates/g0-ir/tests/fixtures/conformance/` contains reference graphs, typed binary inputs and expected outputs, and `manifest.json` (tolerances and supported/unsupported classification). `g0_ir::conformance` reads it for backend tests; the contract a backend plugin meets is in [conformance contract](conformance.md#conformance-corpus).
