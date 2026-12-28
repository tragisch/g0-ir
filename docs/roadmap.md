# G0-IR release roadmap

The [0.6 plan](release-0.6.md) separates the ONNX delivery from backend preparation.
Version numbers after 0.6 are planning targets. The order below governs delivery.
Existing DYN, ONNX and ROAD priorities describe dependencies within their own domains.

| Target | Deliverable | Exit evidence |
| --- | --- | --- |
| 0.6 · ONNX | Optional ONNX import and export, fixed-rank runtime shapes and the first bounded forward Scan. | [ONNX profile](../plugins/onnx/README.md), round trips, negative cases and static compatibility checks. |
| 0.6 · Backend P0 | Separate follow-up before tagging, subject to the [release decision](release-0.6.md#release-decision). Isolate concrete plan preparation from session cache management. | Same public behavior, tested reuse, eviction and failure recovery. |
| 0.7 · CubeCL | Optional static FP32 backend with Bazel and native Metal. Start with MatMul, Add, Mul and ReLU, then Reshape, Transpose, Softmax and required reductions. Reuse weights and buffers across calls. | Execute a multilayer MLP and a concretely specialized ONNX attention graph. Check unsupported profiles, compare fused and unfused results with the reference and measure preparation, first call, warm p50/p95/p99 and transfers. |
| 0.8 · Burn | Optional frontend using burn-capture. Map parameter identity, tensor roles and supported operations to G0-IR and .girw. | Import a trained multilayer model using Burn modules. Compare parameter bytes and predictions across native Burn with fusion, CubeCL, generated Rust and Core AI. Reject unsupported captures explicitly. |
| 0.9 · Dynamic GPU execution | Bind changing input shapes in a long-lived session. Separate model weights, concrete plans and reusable device kernels. | Run variable ONNX attention, return to a previous binding, verify bounded memory, reuse and numerical agreement. Document how the plugin owns a session across calls. |
| Next · Control flow | Extend forward Scan and specify typed If and Loop regions with explicit state and capability negotiation. | Compare branches, empty sequences, loop limits and failed iterations with independent references and ONNX round trips where supported. |
| Later · Further dynamics | Evaluate data-dependent extents, variable sequence storage and KV cache policies by use case. | Require bounded allocation and explicit rejection outside each approved profile. |

Reserve 1.0 for compatibility and stabilization after review of the public IR,
formats and extension points. Training inside G0-IR and a general GPU resource
profile remain separate scope decisions. CubeCL executes tensor graphs. The
[ROAD profile](requirements/roadmap.md) for textures and time uniforms has a
different scope.

The isolated Burn and CubeCL prototypes establish feasibility for a narrow
dense layer. They provide no release evidence for the plugins above.
Independent [dynamic computation](requirements/dynamic-computation.md) and
[ONNX](requirements/onnx-interchange.md) contracts retain their IDs.
