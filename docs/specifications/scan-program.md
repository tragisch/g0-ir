# Scan program, runtime version 2

The first structured-region profile represents one forward Scan over axis 0.
A program has `runtime_version: 2`, a name, two ordered `inputs` (initial carry,
sequence) and two ordered `outputs` (final carry, stacked results), `length`
(a nonnegative integer, an opaque symbolic string or null), and `body` (a
concrete JSON v4 graph). The body takes the carry and one sequence element
and returns the next carry and one output element. Its two input and output
signatures have fixed extents and float32 storage. Carry shape and dtype must
match exactly. The enclosing sequence shapes prepend `length` to the
associated body element shapes. The body owns its inline constants. Implicit
captures, nested regions, recurrent StatePair, nonforward axes and other
arity or type combinations are outside this first profile and are rejected.

A session prepares the body once. Invocation checks both input shapes and
payloads, and an explicit iteration budget, before executing the first step.
It returns the initial carry and an empty output for length zero. The session
holds only the current carry and the declared output accumulation, and commits
no external state on a failed step. Each invocation starts with its supplied
carry. The CLI uses the same typed invocation syntax as runtime version 1,
with a limit of 1,000,000 iterations. The API accepts a caller-selected budget.

ONNX IR 10, opset 18 (Scan version 16) maps to the above profile when the
model consists of a single Scan node over two public inputs and has two
ordered outputs. The body is a standalone, fixed-shape compatible graph.
The enclosing length annotations must agree. Conversion preserves the original
public names and length spelling. The ONNX backend advertises runtime version
2 explicitly. Existing backends continue to use their declared versions.

The built-in Rust backend also advertises runtime version 2. Its standalone
source contains the emitted concrete body and `run_scan(initial, sequence,
steps, budget)`, which returns final carry and flattened scan output.
The caller supplies the number of steps and a budget explicitly.

The CubeCL plugin advertises runtime version 2 as well. It checks the body
against its concrete Metal profile and passes the program on; its runner and
`CubeClScanSession` prepare the body once and run it per step with an explicit
budget ([plan](../plans/cubecl-scan.md)). Other plugins keep the default
rejection of the `Backend::emit_scan` hook.

The pinned ONNX Runtime 1.32.0 CPU implementation rejects an empty Scan
sequence with an internal slicer error. The ONNX 1.24.0 reference evaluator
also rejects zero-length scans with collected outputs. G0-IR evaluates empty sequences
according to the region contract, checked against an independent recurrence.
ONNX Runtime differential evidence covers positive sequence lengths.
REQ-ONNX-008 accepts the independent recurrence for an empty sequence in
the approved profile, while ONNX Runtime empty-sequence parity remains
planned under REQ-ONNX-010.

See the [ONNX Scan specification](https://onnx.ai/onnx/operators/onnx__Scan.html#scan-16).
