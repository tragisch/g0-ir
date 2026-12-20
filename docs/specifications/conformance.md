# Backend conformance

## Conformance Corpus

The 40 graphs in `crates/g0-ir/tests/fixtures/conformance/` are valid regardless of which backends implement them.
The shared corpus must include every registered operation and every supported opset
before optimization. See the [operation inventory](../requirements/operation-inventory.md) for counts.
The manifest records the nm_lib support split. Inputs use either a single float32 file or named
typed files. An `expected` file contains concatenated float32 results. An `outputs` array instead
lists typed files in graph output order. Shapes and logical types come from the graph.
The storage convention matches `TensorValue` (little-endian, one byte per boolean, float32 for
emulated half precision, int64 for int32). The absolute tolerance defaults to 1e-4.

### Contract

A backend plugin meets the corpus when:

1. **Every case ends in one verdict.** The case goes through the pipeline `g0-ir <name>` runs before it calls the plugin (`g0_ir::prepare`: validate, optimize, capability check) and, if the profile accepts it, through the backend's `emit` (with `--weights <corpus directory>` for graphs with external weights). The verdict is *accepted*, *rejected by the profile* or *rejected by the backend* (a rule the profile cannot express).
2. **Rejections are capability errors.** A rejection counts as correct if it is a `BackendError` other than `Validation` or `Optimization`: every corpus graph is valid, so those two mean a bug. A panic is never correct.
3. **The split is pinned.** The `unsupported_*` cases (manifest `"support": "unsupported"`) exercise what the nm_lib profile excludes; for nm_lib the split must equal the manifest exactly. Any other backend derives its split from its own profile, may accept `unsupported_*` cases, and pins the cases it rejects (or accepts) in its tests, so that a profile change shows up as a test change.
4. **Run every accepted case.** Compare typed values and shapes in output order with `compare_typed`. Integers and booleans must match exactly. For finite floats the allowed absolute error is `atol + rtol * abs(expected)`. NaNs match NaNs and infinities match only the same sign. The legacy `compare` entry point accepts flattened float32 results.
5. **What cannot run, is checked on the capability side.** A backend whose target cannot run in CI (Core AI needs macOS 27) checks points 1–3 only.


See the [backend guide](../guides/backends.md) for the test helper and the [corpus results](../verification/backend-conformance.md).

## PyTorch and TensorFlow conversion tests

The tests build the CLI and both backends in a temporary directory. They import
PyTorch modules and TensorFlow SavedModels with the CLI and execute the generated
code in the other framework. Each run compares outputs pairwise between the
native model, the converted model and the Rust reference executor. Shapes and
dtypes must match. Floating outputs must be finite and within absolute error
`1e-5` with zero relative tolerance; integer and boolean outputs compare exactly.

The eight models cover a dense network, an embedding
lookup with int64 IDs and mean and sum reductions, a CNN, grouped dilated
convolution, attention, a residual block, broadcasting and an int64 identity.
Both conversion directions and optimizer settings are exercised with inline
and external weight storage. Weightless models have no package to create.

