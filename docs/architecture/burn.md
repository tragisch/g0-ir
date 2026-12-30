+++
product_id: "G0-IR",
+++

# Burn frontend architecture

Implemented for 0.9 in [`plugins/burn`](../../plugins/burn/README.md) (B0 to B5). [Requirements](../requirements/burn.md)

**Scope.** Static inference graphs with `float32` parameters, `int32`/`int64`
index inputs and Boolean masks; MLP, CNN and attention models; inline and
`.girw` weights. Runtime shapes are not planned for Burn: a second batch size
needs a second capture, and dynamic models use the ONNX or PyTorch frontend.
Training, recurrent state, quantized or reparameterized parameters (such as
LoRA adapters), export to Burn and new opset operations are out of scope.

**Burn version.** Burn is pinned exactly (0.22.1) in a separate workspace,
because it needs a newer Rust compiler than the core's minimum. An upgrade is a
separate change. A serialized-IR CLI plugin and a weights-only import were
considered and rejected: the first needs a second file format tied to one Burn
version, the second cannot rebuild the architecture.

```mermaid
flowchart LR
    M[Trained Burn module] --> I[Inference form]
    I --> C[burn-capture scope]
    C --> IR[GraphIr + recorded values]
    I --> V[Module visitor]
    V --> N[Path, ParamId, TensorId]
    IR --> L[Lowering]
    N --> L
    L --> G[Validated G0-IR graph]
    L --> W[.girw weights]
    L --> R[Capture report]
```

# `DES-BURN-001`: Library frontend called from the user's crate

- **Manual Verification:** true
- **Source:** "docs/requirements/burn.md / REQ-BURN-001, REQ-BURN-002, REQ-BURN-006"

A Burn model is compiled Rust code. Its weight files contain no architecture,
so a generic `g0-ir import burn <file>` command cannot rebuild the computation.
The frontend is therefore a library in `plugins/burn`, called where the model
type is known. It uses an isolated Cargo workspace and Bazel module with its
own lockfiles, like the CubeCL plugin.

The caller passes the inference form of a module, named example inputs and a
closure that calls the model. The library opens one `capture_scope`, moves the
module to the capture device, records the call and declares the boundaries.
Inputs are created outside the scope, because `burn-capture` records tensors
created inside it as constants. The result is a concrete static graph.

An application can still offer the CLI frontend protocol: its own binary named
`g0-ir-import-<name>` writes the JSON document to stdout. The library provides
the document and does not add a protocol version.

# `DES-BURN-002`: Exhaustive lowering of Burn IR

- **Manual Verification:** true
- **Source:** "docs/requirements/burn.md / REQ-BURN-003"

Lower `GraphIr` operations in recorded order. `burn-capture` keeps `Linear`,
`Conv2d`, `Embedding`, `LayerNorm`, `BatchNorm`, `Relu`, `Gelu` and `Softmax`
as single operations, so no pattern matching is needed to recover them. Emit
existing G0-IR operations and no new opset. Where one Burn operation needs
several G0-IR nodes, the decomposition is listed in the published matrix.

Burn's default integer is `int32`. The reference executor computes integers
as `int64`, so the lowering widens `int32` values and rejects operations that
the executor offers only for floats, such as integer reductions.

Validate attributes before creating nodes. Convert tensor statuses such as
`ReadWrite` to plain value uses, because G0-IR values are immutable. Recheck
every inferred shape and dtype against the shape and dtype recorded by Burn
and fail on a mismatch. Unsupported variants end in one error path.

# `DES-BURN-003`: Parameter identity through tensor identifiers

- **Manual Verification:** true
- **Source:** "docs/requirements/burn.md / REQ-BURN-004, REQ-BURN-005"

After moving the module to the capture device, a module visitor records the
path, `ParamId` and capture `TensorId` of every parameter. Cloned router
tensors keep their identifier, so operands in the recorded graph can be joined
with this table. Values come from `CapturedGraph::values`.

Moving a module to the device may register a shared parameter once per path.
Join such entries by `ParamId` before writing weights. Never identify a
parameter by equal shape or content. Persisted running statistics follow the
same path rules: stage B0 showed that the visitor exposes them. They share
storage between module clones, so the library keeps the caller's tensors and
restores them after the capture, also after a panic in the forward closure.

The module path is the portable name in the graph and weight package. `ParamId`
stays in the capture report, because it is Burn-specific and is not part of the
G0-IR wire format.

# `DES-BURN-004`: One oracle for all comparisons

- **Manual Verification:** true
- **Source:** "docs/requirements/burn.md / REQ-BURN-007, REQ-BURN-008"

Burn CPU inference produces expected outputs once per trained fixture. All
other runs compare with those saved values, so differences do not accumulate
along a chain of backends. Fixtures record weights, inputs, outputs, tolerances
and provenance. Regular tests use the saved fixtures. Training and native GPU
runs belong to explicit verification commands: `reproduce.py` for the CPU
evidence and the Mantra `--burn` collector for Burn Metal with fusion, CubeCL
and native Core AI. A backend that rejects a model must do so in its
capability check, with a reason the collector pins. The models are shared by
the fixture generator and the native run (`examples/models/mod.rs`), so Burn
Metal runs the same trained weights.
