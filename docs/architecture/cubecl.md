+++
product_id: "G0-IR",
+++

# CubeCL backend architecture

Implemented and [verified](../../plugins/cubecl/verification/README.md) on native Apple
Silicon Metal. [Requirements](../requirements/cubecl.md) · [API and CLI](../../plugins/cubecl/README.md)

```mermaid
flowchart LR
    G[Concrete G0-IR graph] --> P[ExecutionPlan + MemoryPlan]
    P --> S[CubeClSession]
    W[Inline / GIRW weights] --> S
    X[Repeated inputs] --> S
    S --> K[Metal dispatches and buffers]
    K --> Y[Ordered outputs]
```

**Scope.** FP32 tensors up to rank 4, the operations of the published profile,
runtime shapes (version 1) and forward Scan (version 2). Outside the backend:
masks and `Where` beyond the ReLU and copy forms, `GELU`, integer inputs and
`Gather`, convolution, `BatchNorm2D`, zero extents, data-dependent shapes, KV
caches, request batching, If/While regions and a device-resident Scan carry.
The carry returns to the host after each step.

**CubeCL version.** The plugin pins CubeCL exactly with its own lockfile and
keeps all CubeCL types inside `plugins/cubecl`, so the core and the graph format
stay independent of it. An upgrade is a separate change with a concrete reason
(a fix, new hardware, a new macOS version). It reruns all profile, session and
Metal tests and compares paired timings with the previous version. All kernels
live in this repository.

# `DES-CUBECL-001`: Optional plugin and persistent session API

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-001, REQ-CUBECL-008"

Isolated Cargo workspace and Bazel module with CubeCL 0.11.4
(`std`, `metal-native`), independent lockfiles and crate_universe.
Protocol v1 provides discovery without a GPU, prepared JSON and
`--bundle` output. The Rust session and CLI runner execute concrete
graphs; nm_lib retains its independent C-API backend and session.

# `DES-CUBECL-002`: Lower the concrete execution plan

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-002, REQ-CUBECL-003"

Reuse core validation, optimization, ExecutionPlan and MemoryPlan.
Lower ValueIds into ordered dispatches for contiguous FP32 tensors up
to rank 4 (MatMul rank 2–3). Validate shape, layout and axes before
dispatch. Runtime envelopes require explicit concrete specialization.

# `DES-CUBECL-003`: Session-owned resources

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-004, REQ-CUBECL-005"

Resolve inline/GIRW constants and upload them once. Reuse GPU slots with
compatible capacity and disjoint inclusive lifetimes. One thread-owned
client/stream retains handles, validates inputs before writes and reads
only ordered outputs. Device errors invalidate the session. Dropping
it releases owned handles; allocator caches are accounted for separately.

# `DES-CUBECL-004`: Safe kernel selection and fusion

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-006"

Use four rows per thread for M ≥ 128, K ≥ 256, N ≥ 128; one otherwise.
Fuse adjacent MatMul/Add/ReLU with a ready column bias and single-use,
unexposed intermediates. Reassign storage using adjusted lifetimes.
`--no-optimize` disables fusion and generic optimization. The runner
skips generic reoptimization of prepared JSON. cubek remains an isolated
benchmark comparator.

# `DES-CUBECL-005`: Comparable measurements

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-007, REQ-CUBECL-009"

Compare identical inputs and weights with numerical checks. Separate
setup, first call, warm host-to-host and resident-device diagnostics;
report dispatches, transfers, p50/p95/p99 and sync tails.

[Kernel and benchmark evidence](../../plugins/cubecl/benchmarks/README.md) ·
[Release and Mantra evidence](../../plugins/cubecl/verification/README.md) (9/9 CubeCL
contracts verified on Metal, core checks on macOS and Linux).

# `DES-CUBECL-006`: Transformer operations

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-010, REQ-CUBECL-011, REQ-CUBECL-012, REQ-CUBECL-013"

MatMul, Div and LayerNorm are implemented. Shapes stay padded to four axes, as in the existing schedule.

- **MatMul:** split the output batch index into its two axes and give each operand
  one stride per axis. A broadcast axis has stride zero. Counts and strides are
  compile-time arguments. Without an outer axis the kernel keeps the plain batch
  index, so rank 2 and 3 gain no division. Row variants and MatMul/Add/ReLU fusion keep their rules.
- **Div:** the broadcast kernel takes a compile-time operation selector for add,
  multiply and divide. Fusion still accepts only Add.
- **LayerNorm:** one invocation handles one row, whose width is the product of the
  normalized axes. It computes mean, population variance and the normalized values,
  then applies the optional scale and bias. Sums use the eight lanes and final
  order of the reference executor, which keeps rounding comparable. Compile-time
  flags select the operands. A missing operand repeats the input binding and is
  never read, as the MatMul kernel already does for its bias.

Each operation enters the capability profile in the same change as its kernel.
The profile keeps rejecting data types and operations that the kernels lack.

- **NaN-preserving ReLU:** the ONNX importer writes ONNX `Relu`, which keeps NaN,
  as `Where(Less(x, 0), 0, x)`; G0-IR `ReLU` maps NaN to zero. The profile lists
  `Less`, `Where` and `bool` for this form only. Before preparation the plugin
  replaces each such pair by one `ReLU` node with the metadata
  `g0_ir_cubecl.relu = nan_preserving` and runs it with a kernel that keeps NaN; it
  does not fuse into a MatMul. Any other `Less`, `Where` or `bool` value is rejected,
  in concrete graphs and when a runtime model is loaded. Prepared graphs of this
  plugin carry the metadata; other executors read the node as a plain `ReLU`.

# `DES-CUBECL-007`: Runtime session with shared constants

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-014, REQ-CUBECL-015, REQ-CUBECL-017"

The Rust session, the plugin and the runner are implemented.

```mermaid
flowchart LR
    E[Runtime envelope] --> R[RuntimeGraph]
    I[Inputs with shapes] --> B[Bind and specialize]
    R --> B
    B --> C{Plan cached?}
    C -- no --> N[Prepare plan and buffers]
    C -- yes --> X[Execute]
    N --> X
    W[Constants, uploaded once] --> X
```

`CubeClRuntimeSession` owns the loaded `RuntimeGraph`, one client, the constant
buffers and an ordered cache of concrete plans. The key is the list of input
shapes. Each plan owns its schedule and its input, temporary and output buffers.

- **Binding:** the core binds and checks shapes. The plugin checks its own limits
  on the specialized graph. Both happen before any write, so a rejected call
  leaves the session usable.
- **Constants:** constants whose data is bit-identical to the model are uploaded once
  and shared for the session. External weights are read once. Constants that the
  optimizer derives from them, such as the folded weight transposes of a PyTorch
  `Linear`, are shared by content too and released when no retained plan uses them.
- **Cache:** at most eight plans, least recently used first. An optional byte
  limit covers plan buffers without shared constants. Older plans are dropped until
  the new one fits the limit and the device memory. A plan that cannot fit is
  rejected before allocation and evicts nothing.
- **Errors:** a device error invalidates the session with all plans.
- **Plugin protocol:** the profile advertises runtime version 1. The Rust plugin
  helper passes an envelope to `Backend::emit_runtime` only if the profile
  advertises it, after `Capabilities::check_runtime` checked operations and dtypes.
  Other backends keep the current error. The CubeCL plugin also checks state,
  outputs, ranks, layouts and external weights, and writes the envelope unchanged.
- **Runner:** a runtime model runs all invocations of one input file in one
  `CubeClRuntimeSession`. The whole file is read before Metal starts; an invalid
  invocation fails the run without output.

`CubeClSession` keeps its API and behavior for concrete graphs.

# `DES-CUBECL-008`: Kernels with runtime sizes

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-016, REQ-CUBECL-018"

Implemented for the Rust runtime session.

CubeCL 0.11.4 keeps every compiled Metal pipeline for the lifetime of its device
context. Dynamic sessions therefore pass extents, strides and widths as runtime
values. Only choices whose number depends on the model, or that have a few fixed
values, stay compile-time: binary operation, MatMul rows, fusion, optional operands,
the batch split, the collapsed rank and dense operands of index kernels, and
sizes that a constant fixes. K and N of a MatMul with a constant right operand and
the width of a LayerNorm with a constant scale or bias stay compile-time; that
LayerNorm keeps the kernel of concrete sessions.

- **MatMul:** row limits are resolved before the inner loop; rows past the end
  repeat the last row and are never written.
- **Index kernels:** broadcast, `Transpose`, `Reshape` and the kept axes of a
  reduction drop unit axes and merge axes that every operand reads contiguously.
  Inner axes divide by multiplication with constants computed on the host
  (Granlund and Montgomery), exact for every 32-bit index; powers of two shift.
  Broadcasts with an innermost extent divisible by four compute four outputs per
  invocation.
- **Rows:** LayerNorm and reductions walk their runs in unrolled groups without
  changing the order of additions. A LayerNorm whose width is a multiple of four
  reads and writes its rows as vectors of four values; other widths use the
  scalar kernel.

Concrete sessions keep compile-time sizes and their speed. Both forms use the same
accumulation order and give bit-equal results. Kernels without sizes, such as ReLU,
are shared. `CubeClSession::kernel_variants` and
`CubeClRuntimeSession::kernel_variants` report the compiled variants for tests.

# `DES-CUBECL-009`: Scan session over a prepared body

- **Manual Verification:** true
- **Source:** "docs/requirements/cubecl.md / REQ-CUBECL-019, REQ-CUBECL-020"

`CubeClScanSession` holds a `ScanModel` and one `CubeClSession` prepared for
its concrete body. An invocation first runs `ScanModel::check_shapes` (shapes,
fixed length, budget, sizes) and the payload checks, then runs the body once per
step with the current carry and the next sequence element and appends the
sample to the host output. The carry returns to the host after each step; a
step that fails leaves the caller's tensors untouched, and a device failure
makes the body session unusable as in DES-CUBECL-003. Length zero dispatches
nothing. The plugin advertises runtime version 2 through `Backend::emit_scan`,
which checks the body against the concrete profile and passes the document on;
the runner requires `--budget` for Scan programs. Tanh is an elementwise
kernel shared by concrete and runtime sessions. The ONNX importer writes a
public Identity output as `Where(c, x, x)` with a constant scalar `bool`; the
rewrite of DES-CUBECL-006 turns it into a Reshape of `x` to its own shape (a
copy), so a Scan body keeps two distinct outputs.
