# Roadmap

What comes next. Delivered work is listed in the [CHANGELOG](CHANGELOG.md);
open work items are the requirements marked `Planned: true`.

## 0.9.0 (release candidate)

- Run the [candidate procedure](verification/release-candidate.md) on Linux
  x86-64 and with the optional backends. The macOS ARM64 run is
  [done](verification/rc-0.9-macos.md).
- Publish 0.9.0 on crates.io.

## Next

- **Control flow in backends and importers.** Typed If/While regions run in the
  reference executor; backends and importers do not support them yet
  (REQ-ONNX-009).
- **Broader program capabilities.** Advertise region support in capability
  profiles and visualize regions (REQ-DYN-018).

## Later

- **More hardware.** CUDA, Vulkan and ROCm for CubeCL, and framework-native GPU
  execution for PyTorch and TensorFlow. Each needs its own conformance and
  performance evaluation.
- **Further dynamics.** Data-dependent extents, variable sequence storage and
  KV caches with bounded allocation.
- **Training.** Portable parameter identities and training steps (REQ-DYN-012
  to REQ-DYN-016). Each step needs its own scope decision first.
- **New value types and operations.** Complex and sparse tensors, structured
  values, `CumSum`, `TopK`, FFT, native quantized arithmetic, streaming and a
  GPU compute profile ([roadmap requirements](requirements/roadmap.md)).

Version 1.0 is reserved for compatibility and stabilization.
