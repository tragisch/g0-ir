+++
product_id: "G0-IR",
+++

# CubeCL backend (0.7)

Native Metal, FP32. [Plugin guide](../../plugins/cubecl/README.md). [Release evidence](../../plugins/cubecl/verification/README.md).
Design links refer to the CubeCL architecture.
REQ-CUBECL-010 to REQ-CUBECL-013 cover the transformer extension (0.7 C).
REQ-CUBECL-014 to REQ-CUBECL-018 cover dynamic execution (0.8);
REQ-CUBECL-016 to REQ-CUBECL-018 are implemented.
REQ-CUBECL-019 and REQ-CUBECL-020 cover Scan on CubeCL.

# `REQ-CUBECL-001`: Build and discover an optional CubeCL backend

- **Parents:** ["PRD-009"]
- **Design:** "DES-CUBECL-001"
- **Source:** "plugins/cubecl/README.md / Install; docs/requirements/release.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** Build the plugin with Bazel and locked Cargo on macOS ARM64, query the installed CLI profile, execute a Metal smoke kernel and identify the device. Core build/tests on macOS and Linux require no CubeCL/GPU SDK. Check missing plugin/device errors; record pins, licenses, compiler and features.


# `REQ-CUBECL-002`: Admit only the supported concrete tensor profile

- **Parents:** ["PRD-005"]
- **Design:** "DES-CUBECL-002"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/plugin-protocol.md"
- **Method:** "Conformance"
- **Backend:** "CubeCL"

**Acceptance.** Round-trip profile v1 and pin accept/reject verdicts for all 40 corpus graphs. Reject unsupported dtype, state, quantization, runtime version 2, layout, rank, shape, axes, attributes and operations before dispatch. Include invalid graphs, overflow, zero extents outside profile and missing data. Valid unsupported graphs yield capability errors. Accept explicitly specialized ONNX attention. Check restrictions beyond schema v1 in the backend. `Less`, `Where` and `bool` are accepted only as the NaN-preserving ReLU `Where(Less(x, 0), 0, x)` of ONNX imports; any other use is rejected.


# `REQ-CUBECL-003`: Prepare and execute graph-derived kernel schedules

- **Parents:** ["PRD-002"]
- **Design:** "DES-CUBECL-002"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/graph.md"
- **Method:** "Differential"
- **Backend:** "CubeCL"

**Acceptance.** Run documented MatMul, Add, Mul, ReLU, Reshape, Transpose, Softmax, ReduceSum/Mean signatures. Test odd sizes, scalar/broadcast shapes, batched MatMul, axes/permutations, fan-out and ordered multiple outputs. Compare accepted cases, non-binary FP32 data, multilayer MLP and concrete ONNX attention with reference/corpus through the plugin session.


# `REQ-CUBECL-004`: Resolve inline and external FP32 weights

- **Parents:** ["PRD-003"]
- **Design:** "DES-CUBECL-003"
- **Source:** "docs/specifications/weights.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** Compare inline and GIRW v2 parameter bytes before upload and model outputs with reference. Test reused references, missing packages, incorrect sizes and checksums; preparation fails without partial usable session. Constants upload once per session and remain unchanged when inputs change.


# `REQ-CUBECL-005`: Retain device resources in a prepared session

- **Parents:** ["PRD-006"]
- **Design:** "DES-CUBECL-003"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/graph.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** Compare 1,000 alternating deterministic inputs including zeros; count preparations, buffer allocations, transfers and kernel reuse. MLP and attention have no intermediate host transfers or new logical buffers after preparation. Verify safe reuse with fan-out/retained outputs, bounded reserved memory, independent sessions, validated inputs, failure/retry and drop. Distinguish driver/allocator caches from owned resources.


# `REQ-CUBECL-006`: Apply safe kernel fusion and matrix specialization

- **Parents:** ["PRD-004"]
- **Design:** "DES-CUBECL-004"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/graph.md"
- **Method:** "Differential"
- **Backend:** "CubeCL"

**Acceptance.** Compare unfused/fused MatMul/Add/ReLU with ReferenceExecutor across odd and realistic shapes, reordered operations, exposed intermediates, fan-out and non-binary weights. Verify --no-optimize disables generic optimization and fusion. Evaluate one-, four-, eight-row and existing library kernels. Count dispatches, materialized outputs and transfers; pin selection and device limits.


# `REQ-CUBECL-007`: Deliver equivalent numerical semantics

- **Parents:** ["PRD-002"]
- **Design:** "DES-CUBECL-005"
- **Source:** "docs/specifications/operations.md; docs/specifications/conformance.md"
- **Method:** "Conformance"
- **Backend:** "CubeCL"

**Acceptance.** Compare every accepted typed corpus output in order and shape with existing expectations. Test signed zero as required, NaN, signed infinities, extreme values, stable softmax, reductions and MatMul accumulation. Use corpus tolerances, justify supplemental tolerances, require finite expected values to remain finite and any supported nonfloating value to match exactly. Reject unsupported structural semantics before dispatch.


# `REQ-CUBECL-008`: Expose deployment and repeated execution through the plugin

- **Parents:** ["PRD-005"]
- **Design:** "DES-CUBECL-001"
- **Source:** "docs/specifications/plugin-protocol.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** Discover g0-ir-cubecl and query capabilities without device setup. Emit canonical prepared JSON preserving ports and weight references. Run via Rust session API and runner on Metal; verify two distinct inputs in one process/session. Check stdin/stdout/stderr, --weights, --out, --no-optimize, invalid arguments and failure exit. Pass runtime version 1 as in REQ-CUBECL-017, reject version 2 and accept explicit specialization. Document build, device selection and API/CLI.


# `REQ-CUBECL-009`: Record reproducible execution and resource evidence

- **Parents:** ["PRD-006"]
- **Design:** "DES-CUBECL-005"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/conformance.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** Execute fresh deterministic dense, MLP and concrete attention benchmarks on native Metal. Verify numerical agreement, complete samples, stable prepared resources, dispatch counts and transfer accounting for fused/unfused and resident calls. Record setup, first call and warm timings in internal evidence. For development comparisons use identical graph/weight/input artifacts, record device, versions, options, p50/p95/p99 and diagnose tails with paired controls. Timing ratios inform optimization decisions.


# `REQ-CUBECL-010`: Multiply rank-4 matrices with two batch axes

- **Parents:** ["PRD-002"]
- **Design:** "DES-CUBECL-006"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/operations.md"
- **Method:** "Differential"
- **Backend:** "CubeCL"

**Acceptance.** Compare rank-4 MatMul with ReferenceExecutor for equal batch axes, broadcasting of either axis on either operand, both axes broadcast in opposite directions and mixed operand ranks 2 to 4. Cover odd matrix sizes and all row variants, optimized and unoptimized. Rank-2 and rank-3 results, dispatch counts and fusion decisions remain unchanged from the saved baseline. Reject incompatible batch shapes before dispatch.


# `REQ-CUBECL-011`: Divide FP32 tensors with broadcasting

- **Parents:** ["PRD-002"]
- **Design:** "DES-CUBECL-006"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/operations.md"
- **Method:** "Differential"
- **Backend:** "CubeCL"

**Acceptance.** Compare Div with ReferenceExecutor for equal shapes, a scalar divisor, a scalar dividend and broadcasting on both operands up to rank 4. Operand order is preserved. Test zero divisors, signed zero, infinities, NaN and very small and large finite values against the reference result. Metal flushes subnormal operands and results to signed zero; pin and document this difference.


# `REQ-CUBECL-012`: Normalize trailing axes with LayerNorm

- **Parents:** ["PRD-002"]
- **Design:** "DES-CUBECL-006"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/operations.md"
- **Method:** "Differential"
- **Backend:** "CubeCL"

**Acceptance.** Compare LayerNorm with ReferenceExecutor for one, several and all trailing axes, input ranks 1 to 4, no scale or bias, scale only, both operands, default and explicit epsilon. Include width one, constant rows, odd widths and long rows. Fix tolerances before the comparison. Finite expected values remain finite.


# `REQ-CUBECL-013`: Execute a multi-head transformer block

- **Parents:** ["PRD-005"]
- **Design:** "DES-CUBECL-006"
- **Source:** "plugins/cubecl/README.md / Profile and resources; docs/specifications/conformance.md"
- **Method:** "Conformance"
- **Backend:** "CubeCL"

**Acceptance.** Pin the reviewed accept and reject verdict for all 40 corpus graphs and execute every accepted case. Run an unmasked multi-head attention block with LayerNorm, residual connections and a ReLU feed-forward layer through the session and the runner, with at least two heads and a batch larger than one. Compare with ReferenceExecutor over repeated different inputs. Buffers remain stable after preparation and no intermediate returns to the host. Masks, GELU, integer inputs and other operations outside the profile are rejected before dispatch.


# `REQ-CUBECL-014`: Reuse one session across changing tensor shapes

- **Parents:** ["PRD-002"]
- **Design:** "DES-CUBECL-007"
- **Source:** "plugins/cubecl/README.md / Changing shapes; docs/specifications/runtime-shapes.md"
- **Method:** "Differential"
- **Backend:** "CubeCL"

**Acceptance.** Load the ONNX attention envelope once and run at least the shapes (B,S) = (1,3), (4,7), (2,1), (1,3) in one session. Shapes and values match RuntimeSession of the reference executor. Constants are uploaded once for all shapes, and the returning shape prepares no new plan. Conflicting symbols, exceeded bounds, wrong rank, dtype or payload and zero extents are rejected before any GPU write; the next valid call succeeds.


# `REQ-CUBECL-015`: Bound retained plans and GPU buffers

- **Parents:** ["PRD-006"]
- **Design:** "DES-CUBECL-007"
- **Source:** "plugins/cubecl/README.md / Changing shapes; docs/specifications/runtime-shapes.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** Run more shapes than the cache holds and return to an evicted one. The session retains at most eight plans, evicts the least recently used one and prepares an evicted shape again with correct results. Logical buffers and bytes equal the shared constants plus the retained plans. With a byte limit set, retained plan buffers stay within it, and a single larger plan is rejected before allocation. Report allocator memory separately and require that it stops growing over repeated cycles of the same shapes.


# `REQ-CUBECL-016`: Compile kernels independently of the shapes seen

- **Parents:** ["PRD-006"]
- **Design:** "DES-CUBECL-008"
- **Source:** "plugins/cubecl/README.md / Changing shapes"
- **Method:** "Differential"
- **Backend:** "CubeCL"

**Acceptance.** For every operation in the profile, compare runtime-size kernels with ReferenceExecutor and the compile-time kernels across odd sizes, broadcasting, all axes and all fusion and row variants. Run one model with at least 64 different shapes: the number of distinct kernel variants is bounded by the model's operations and variant choices and does not grow with further shapes. Concrete sessions keep byte-identical outputs, dispatch counts, buffers and transfers compared with the saved baseline. Warm calls stay within the p10 ratios to compile-time kernels fixed after stage D0: 1.4 for MatMul with K and N fixed by the model, 1.9 for MatMul with variable K or N and 1.4 for all other kernels.


# `REQ-CUBECL-017`: Accept runtime graphs in the runner and plugin

- **Parents:** ["PRD-005"]
- **Design:** "DES-CUBECL-007"
- **Source:** "plugins/cubecl/README.md / Changing shapes; docs/specifications/plugin-protocol.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** The profile advertises runtime version 1. The CLI passes a supported envelope to the plugin, which emits it with symbols, bounds, ports and weight references preserved. The runner executes one input file with several shapes in one session. Unsupported operations, dtypes and ranks are rejected when the model is loaded, shape-dependent limits when a shape is bound. Runtime version 2 is outside this requirement; REQ-CUBECL-019 governs it (until 2026-12-30 it was rejected). Concrete graphs keep their current output, and a Rust plugin that does not advertise runtime graphs keeps rejecting them.


# `REQ-CUBECL-018`: Execute a transformer with variable batch and sequence size

- **Parents:** ["PRD-005"]
- **Design:** "DES-CUBECL-008"
- **Source:** "plugins/cubecl/README.md / Changing shapes; docs/specifications/conformance.md"
- **Method:** "Conformance"
- **Backend:** "CubeCL"

**Acceptance.** Import the unmasked multi-head block of REQ-CUBECL-013 with symbolic batch and sequence size from ONNX and from a converted PyTorch template. Run both on Metal through one session each with at least eight shapes in mixed order and compare with the reference executor. No intermediate returns to the host. Record preparation, first call for a new shape, returning shape and repeated shape with dispatches, buffers and transfers.

**Implementation.** The fixtures `plugins/cubecl/tests/fixtures/transformer-onnx.json` (hand-built ONNX graph), `transformer-torch-onnx.json` (`torch.onnx.export` of the module) and `transformer-pytorch.json` (PyTorch template) hold the same block with the same weights, written by `make_transformer_fixtures.py`, which also checks the ONNX graph against the module with ONNX Runtime. The ONNX path needed LayerNormalization and Div import, shape vectors without leftover constants and the NaN-preserving ReLU of DES-CUBECL-006; the PyTorch path needed the exporter to drop expands to the input shape and the runtime session to share folded weight transposes. Measurements: `evidence/cubecl/d5-transformer/`.

# `REQ-CUBECL-019`: Execute forward Scan programs in a prepared session

- **Parents:** ["PRD-005"]
- **Design:** "DES-CUBECL-009"
- **Source:** "plugins/cubecl/README.md / Scan programs; docs/specifications/scan-program.md"
- **Method:** "Integration"
- **Backend:** "CubeCL"

**Acceptance.** The profile advertises runtime versions 1 and 2. The plugin checks a Scan program's body against the concrete profile and passes the program on; the runner executes it with an explicit `--budget`. One session prepares the body once and runs lengths 0, 1, 13 and 1000 of a tanh RNN cell and the ONNX Custom-RNN; carry and stacked outputs match the reference `ScanSession` within `1e-5 + 1e-5·|ref|`. Budget exhaustion and invalid shapes fail before the first dispatch, and the session serves the next valid call. GPU memory in use stays constant across lengths apart from the declared output. Plugins that do not advertise runtime version 2 keep rejecting it.


**Implementation.** `plugins/cubecl/tests/scan_test.rs` runs the tanh RNN cell and `tests/fixtures/custom-rnn.json` (`plugins/onnx/scan_example.py` imported with `g0-ir import onnx`, whose public Identity arrives as `Where(true, x, x)` and runs as a copy); `tools/mantra/cubecl.py` runs the CLI, plugin and runner path. Apple M3: max difference 1.5e-7, 2,048 GPU bytes in use for every length.

# `REQ-CUBECL-020`: Apply Tanh elementwise

- **Parents:** ["PRD-005"]
- **Design:** "DES-CUBECL-009"
- **Source:** "plugins/cubecl/README.md / Scan programs; docs/specifications/operations.md"
- **Method:** "Conformance"
- **Backend:** "CubeCL"

**Acceptance.** Tanh over finite values, large magnitudes, signed zeros, infinities and NaN matches the reference within `1e-5 + 1e-5·|ref|`, with NaN preserved and ±1 at the infinities, in concrete and runtime sessions.

**Implementation.** Elementwise kernel with exact saturation beyond |x| > 9. Apple M3: max difference 1.2e-7 over 1,024 values including the special cases; the conformance graph `standalone_activation` is now admitted and runs on Metal.
