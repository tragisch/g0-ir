# ONNX interchange — static and runtime-shape profile

The conversion plugin implements the following conversion contract.
The version boundary is ONNX IR 8 to 10 for import (IR 8 is what
`torch.onnx.export` writes) and IR 10 for export,
standard domain (empty domain), opset 18, G0-IR JSON v4 and G0-IR opsets 1–5
subject to operation availability. Python 3.14.7 and the exact package versions
are recorded in `requirements-p0.txt`. The pinned PyTorch distribution version
may have a platform-specific runtime build suffix. The corpus uses CPU execution.
No dependency is added to the Rust core.

## Reproduce the corpus

All models are project-authored (MIT). MLP, CNN and single-head attention are
exported with PyTorch 2.14.1 (seed 7, legacy exporter, opset 18); the remaining
models use the official ONNX helper. From the repository root:

```sh
python3.14 -m venv plugins/onnx/.venv
plugins/onnx/.venv/bin/python -m pip install -r plugins/onnx/requirements-p0.txt
plugins/onnx/.venv/bin/python plugins/onnx/corpus.py target/onnx-corpus
```

The generator independently derives reference outputs in PyTorch or NumPy and
checks every ONNX model and its CPU execution. It saves feeds and expected
arrays as NPZ, and actual operators, attributes, ports and inferred types in
`inventory.json`. Floating tolerance is 1e-5 absolute and relative, and typed
integer/boolean values are exact. No generated model or result is required in
Git to reproduce this corpus. The nine cases cover static MLP/CNN, dynamic
attention, external weights, runtime shape computation, fixed zero and unknown
extents, multiple typed ports, conditional control flow and invalid inputs.

Initial Apple Silicon run (2026-12-22): all nine models passed the official
checker and CPU execution against independent outputs (16 input cases). Two
invalid input shapes were rejected. The pinned checker also rejected missing,
truncated, out-of-directory and undersized external weight data. This run
establishes the format-side test oracle. The CLI conversion tests below
provide independent G0-IR evidence.
The recorded operator inventory is in `model-inventory.json`.

Run the model-file boundary tests with the same environment:

```sh
plugins/onnx/.venv/bin/python -m unittest discover -s plugins/onnx -p test_model_files.py -v
```

These tests exercise checked loading, inline and external writing, failure
cleanup and rejection of an existing output bundle. The CLI-level contract
is exercised through the frontend and backend entry points in `test_cli.py`.

## Import matrix

| ONNX operation | Accepted variant and roles | G0-IR mapping | Gate |
| --- | --- | --- | --- |
| Graph input, initializer, Constant | dense f32/i32/i64/bool, no overridable initializer, raw or typed values | Input/Constant, ordered named ports | P1 |
| Gemm | rank-2 f32 A/B, optional broadcast f32 bias, alpha=beta=1, transA=0, transB=0/1 | optional Transpose, MatMul, Add | P1 |
| MatMul | rank >=2 f32, compatible batch and contraction dimensions | MatMul | P1 static, P2 dynamic |
| Add, Mul | f32 broadcast; Add also i32/i64 only within matching integer semantics | Add/Mul | P1 |
| Relu | f32, including NaN | Less/Where with scalar zero | P1 |
| Less, Greater | matching f32, broadcast | Less/Greater | P1 |
| Conv | rank-4 NCHW f32 input, OIHW weights, optional channel bias, explicit pads, strides, dilations, group; kernel_shape must match weights | Conv2D | P1 |
| Transpose | f32, explicit valid permutation | Transpose | P1 static, P2 dynamic |
| Softmax | f32, valid axis | Softmax | P1 static, P2 dynamic |
| Equal | matching broadcast i32/i64/bool | Equal | P1 |
| Identity | supported dense dtype | the input value; a graph output keeps its own name as Where with a true scalar condition and identical operands | P1 |
| Where | bool condition, matching supported dense operand types | Where | P1 |
| Shape, Gather, Unsqueeze, Concat, Reshape | full input Shape, shape values i64, axes 0/-1 for shape-vector gather/concat, Unsqueeze only of a scalar shape value with axes [0] or [-1], constant indices and fixed rank; reshape input may contain 0/-1 with allowzero=0/1 | dimension-derived shape vectors and runtime Reshape, or proven concrete targets; shape computations that no node reads afterwards are left out | P2 |
| Tanh | f32 | Tanh | P3 |
| LayerNormalization | f32 input, scale and optional bias of exactly the fixed trailing extents from `axis`, `epsilon`, `stash_type=1`, one output | LayerNorm | P2 |
| Div | f32 broadcast | Div | P2 |
| Scan | one forward axis-0 region, concrete float32 ports, one carry and one sequence | runtime version 2 Scan program | P3 |
| If, Loop | typed regions, captures and carry | planned | P3 |

## Export matrix

| G0-IR operation | ONNX form | Restrictions |
| --- | --- | --- |
| Input, Constant | value info, initializer | ordered public ports, dense f32/i32/i64/bool |
| MatMul, Add, Mul | same-name ops | compatible ranks and broadcast, dtype as above |
| ReLU | Greater/Where with scalar zero | f32, preserving G0-IR NaN behavior |
| Tanh | Tanh | f32 |
| Div | Div | f32 broadcast |
| LayerNorm | LayerNormalization | f32; `axis` from `normalized_shape`, `stash_type=1`; a missing scale becomes ones |
| Scan program | Scan | [runtime version 2 profile](../../docs/specifications/scan-program.md) |
| Less, Greater | same-name ops | matching f32 |
| Conv2D | Conv | NCHW/OIHW, explicit pads/strides/dilations/group |
| Transpose, Softmax, Equal | same-name ops | explicit permutation/axis, types as above |
| Where | Where | bool condition with matching supported dense operands |
| Gather, Concat, Reshape | same-name ops with shape tensor input for Reshape | shape computation and dynamic inputs require P2; constant target may be P1 |
| Other operations | rejected unless explicitly added to the profile | no approximation or implicit lowering |

Both matrices reject other domains, incompatible IR/opset versions, unsupported
attributes, sparse/sequence/optional values, quantization and unsupported rank or
shape constraints. Static P1 requires concrete shapes. Dynamic P2 uses the
[runtime version 1 contract](../../docs/specifications/runtime-shapes.md).
Fixed, named and unknown extents remain distinct. Shape-vector expressions
are emitted as ONNX Shape/Gather and integer arithmetic. Public arithmetic
constraints and dimension bounds without an ONNX equivalent are rejected.
The static G0-IR corpus verdicts are pinned in `conformance-verdicts.json`.
The profile accepts 17 optimized and 15 unoptimized cases out of 40;
each accepted case is executed using ONNX Runtime and the Rust reference.
Dynamic attention, external MatMul, Shape/Gather/Concat/Reshape and unknown
extents are exercised through both conversion directions. A transformer block
exported by `torch.onnx.export` (opset 18, dynamic batch and sequence) is imported,
compared with ONNX Runtime at several shapes, exported again and run on CubeCL.
`Unsqueeze` of data tensors is not imported.

The current target models require no new numeric kernel for the static MLP/CNN
subset. Gemm, Identity and Relu need explicit semantic lowering. The Relu
decompositions preserve the respective NaN behavior in both directions. Attention additionally
uses runtime batch/sequence binding for its MatMul, Transpose, Mul and
Softmax. The Shape example uses dimension-derived shape vectors with runtime
specialization. The existing load-time JSON template format remains supported.

## Protocol and files

Install the optional frontend and backend into the plugin environment:

```sh
plugins/onnx/.venv/bin/python -m pip install ./plugins/onnx
export PATH="$PWD/plugins/onnx/.venv/bin:$PATH"
g0-ir import onnx model.onnx > graph.json
g0-ir onnx graph.json --out output -- --external
```

Frontend: `g0-ir import onnx model.onnx` discovers `g0-ir-import-onnx`, sets
protocol 1 and receives a single JSON document on stdout. Errors use stderr and
nonzero status. Import defaults to embedded G0-IR constants; an external GIRW
mode must explicitly specify its output directory and use existing GIRW writer
contracts. ONNX external data is resolved relative to its model directory.

Backend: `g0-ir onnx graph.json --out directory` discovers `g0-ir-onnx`, queries
`--capabilities`, then sends prepared JSON on stdin. The plugin requires
`--out`, writes `model.onnx` and optionally `model.data`, and emits no binary
stdout. `--weights` resolves GIRW through the existing core contract;
`--no-optimize` preserves the input graph. No protocol change is needed for
static files. The backend advertises runtime version 1 explicitly and receives
the runtime envelope for variable-shape graphs. Missing optional Python packages, unsupported variants and invalid
file references return stderr diagnostics and nonzero exit status. External
locations must be relative to and contained in the model directory; validate
file type, bounds, expected byte length and consistency before reading.
Write staged output files, validate the entire model, and publish the model
file last; failure must not report a partial model as successful. Do not silently
overwrite existing model bundles. `model_files.py` implements the checked
file boundary; the CLI must own and serialize writes to its output directory.
CLI-level behavior is covered in `test_cli.py`, including independent runtime
comparison, GIRW resolution and ONNX external data. To run all ONNX tests:

```sh
cargo build --locked -p g0-ir --bin g0-ir
G0_IR_CLI="$PWD/target/debug/g0-ir" plugins/onnx/.venv/bin/python -m unittest discover -s plugins/onnx -v
```

Static regression gates REQ-DYN-001–004 apply independently.

## P3 Custom-RNN

Generate the project-authored forward Scan example and exercise its public
ports using the optional plugin and CLI:

```sh
plugins/onnx/.venv/bin/python plugins/onnx/scan_example.py /tmp/custom-rnn.onnx
g0-ir import onnx /tmp/custom-rnn.onnx > /tmp/custom-rnn.json
g0-ir run /tmp/custom-rnn.json --shape H0=1,2 --shape X=2,1,2 --input H0=0.2,-0.3 --input X=0,0.2,0.4,0.6
g0-ir onnx /tmp/custom-rnn.json --out /tmp/custom-rnn-roundtrip
g0-ir rust /tmp/custom-rnn.json > /tmp/custom-rnn.rs
```

The test uses the same deterministic model and its NumPy recurrence, comparing
Reference, ONNX Runtime and compiled standalone Rust. The pinned ONNX Runtime
1.32.0 rejects empty Scan sequences with an internal slicer error; Reference
and compiled Rust return the initial carry and an empty sequence.
