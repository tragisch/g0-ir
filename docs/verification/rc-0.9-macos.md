# 0.9.0 release candidate, local macOS run

Collected on 2026-12-30 on macOS 27.4 ARM64 (native process) with Rust 1.99.1
and Bazel 9.3.3 at revision `069b1e8`, before publication. This is one half of the
[candidate procedure](release-candidate.md); the Linux x86-64 half and the
combined evidence archive are still open. Results stay local; this page
records them.

| Check | Result |
| --- | --- |
| `cargo fmt --all --check`, `cargo clippy --locked --workspace --all-targets -- -D warnings`, `tools/testing/buildifier.sh check` | passed |
| `cargo test --locked --workspace --all-targets` | passed |
| `//tools/testing:unit_tests` | passed |
| Mantra `--check-cargo`, diff against the [tracked matrix](traceability.md) | identical: 128 verified, 66 skipped, 2 partial, 19 planned |
| Mantra `--check-release` (packaged crates, consumers on Rust 1.85.0 and 1.99.1) | passed: 138 verified |
| Mantra `--check-release --onnx --cubecl --burn --coreai-native --local-backends` | passed: 188 verified, 6 skipped, 2 partial, 19 planned |
| `//tools/testing:mutations` (72 faults) | 72 detected |
| Mantra `--check-cargo --local-backends --nm-lib-archive`, archive built from nm_lib at `cb323c4` | passed: REQ-NMLIB-001 to 006 verified |

Remaining skips with all local options: REQ-COREAI-005, 008 and 009 need the
Linux snapshot evidence (`--coreai-benchmark-evidence`); REQ-REL-006 follows
publication. The nm_lib run covers macOS ARM64 only; the candidate workflow
still needs `G0_IR_NM_LIB_DIR` and `G0_IR_NM_LIB_ARCHIVE` on its runner. Partial: REQ-BURN-003 (quantized and custom operations cannot be
recorded in Burn 0.22.1) and REQ-BURN-008 (Linux run).
