# G0-IR release roadmap

The next published release is 0.9. The source tree carries version 0.9.0 as an unpublished release candidate; the [candidate procedure](verification/release-candidate.md) has [run locally on macOS ARM64](verification/rc-0.9-macos.md) and still needs Linux x86-64, the optional backends on the candidate runner and publication. It collects the 0.6 to 0.8 milestones, which
are developed and verified locally without separate releases. Each backend keeps
its own acceptance criteria. The full [candidate procedure](verification/release-candidate.md)
runs once for 0.9 on macOS and Linux, including optional backends, mutation tests
and repeated backend-preparation measurements.

| Target | Status | Deliverable and exit evidence |
| --- | --- | --- |
| 0.6 · ONNX | Merged on main | Optional import/export, fixed-rank runtime shapes and bounded forward Scan. [ONNX profile](../plugins/onnx/README.md) and round-trip tests. |
| 0.6 · Backend P0 | Verified on main | Concrete plan preparation and cache management. [macOS/Linux evidence](verification/backend-preparation.md); repeat on the 0.9 candidate. |
| [0.7 A · Core AI optimization](release-0.7-coreai.md) | Implemented, local verification | Native macOS 27 prepared inference, persistent inputs, CPU/GPU/Neural Engine specialization preferences. [Native verification](../plugins/coreai/verification/README.md). Cross-platform review follows with the 0.9 candidate. |
| 0.7 B · CubeCL | Implemented and verified on main | Optional static FP32 Metal backend, persistent sessions, MLP, specialized ONNX attention and kernel fusion. [Architecture](architecture/cubecl.md) · [Verification](../plugins/cubecl/verification/README.md). |
| [0.7 C · CubeCL transformer operations](plans/cubecl-transformer.md) | Implemented and verified locally, not published | Rank-4 `MatMul`, `Div` and `LayerNorm` on Metal; multi-head transformer block compared with the reference executor. Basis for 0.8 and 0.9. |
| [0.8 · Dynamic execution on CubeCL](plans/cubecl-dynamic.md) | Implemented locally, not published: runtime session, runtime-size kernels, plugin, runner, PyTorch template conversion and dynamic transformer from ONNX and PyTorch | One CubeCL session for changing batch and sequence sizes, shared weights, bounded memory and compiled kernels. Runtime graphs from ONNX and PyTorch. |
| [0.9 · Burn](plans/burn.md) | B0 to B5 implemented locally: capture library, operation profile, parameter identity, weights, trained fixtures and comparisons with Burn Metal, reference, Rust, CubeCL and Core AI. Linux run open. Next published release | `burn-capture` frontend for trained static models, parameter identity and cross-backend numerical equivalence. No dynamic shapes. |
| [Next · Dynamic Core AI sessions](plans/coreai-dynamic.md) | Implemented locally, not published: runtime graphs with dynamic dimensions, one native session for changing bindings, signature check | Changing bindings in one native session, using the 0.8 results. CPU-only refused for dynamic models (Core AI beta finding). |
| Next · Control flow | [Scan on CubeCL](plans/cubecl-scan.md) and [typed If/While regions](plans/regions.md) on the reference executor implemented locally, not published; region backends and importers open | Run Scan bodies on CubeCL, extend forward Scan and specify typed If/Loop regions; verify branches, sequence limits and failures. |
| Later · Hardware support | Evaluation | CUDA, Vulkan and ROCm for CubeCL; framework-native GPU execution for PyTorch and TensorFlow. Each runtime requires its own conformance and performance evaluation. CubeCL CPU support is deferred. |
| Later · Further dynamics | Evaluation | Data-dependent extents, variable sequence storage and KV cache policies with bounded allocation. |

ONNX provides bidirectional graph exchange. Burn joins the
existing frontends for static graphs only; ONNX and PyTorch supply dynamic ones.
Backends are independently selectable through G0-IR capability profiles.
Standalone Rust provides dependency-free CPU deployment, nm_lib uses its
direct C API, and PyTorch and TensorFlow retain their framework integration.
Core AI and CubeCL are peer backends with independent hardware targets.
Each supported device is documented according to its verified runtime profile.

Reserve 1.0 for compatibility and stabilization. Training and the complementary
[ROAD profile](requirements/roadmap.md) remain independent scope decisions.
The [DYN](requirements/dynamic-computation.md) and [ONNX](requirements/onnx-interchange.md)
contracts retain their IDs.
