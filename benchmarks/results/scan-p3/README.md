# Scan P3 static-path regression check

The approved Scan region is opt-in. The static graph benchmark compares the
same 13 workloads against the original P0 and preceding runtime-shape P2
executables. All programs use the same optimized Bazel configuration and
fixtures as the [P0 reports](../dynamic-p0/README.md). Linux builds use the
same isolated checkout and linker configuration documented there.

The initial `*-paired.json` reports contain five alternating rounds.
The final candidate also includes generated Rust Scan support. The
`*-final-paired.json` reports rotate all six permutations of the three
executables, with 50 warmup calls and 500 samples per round. Each records
preparation, p50, p95, allocation counts and allocated bytes. The Linux
final Core/BUILD patch SHA-256 is
`9aa638a870b7f97d4ebb4e65a868e3993b906e9c64f514c486de42c83fad2666`.
The checked-out revisions and uncommitted source qualification match the P0
reports. No change was pushed.

The reproducible runner is [same-build-paired.py](../dynamic-p0/same-build-paired.py).
Pass the checkout, P0 executable, P3 executable, report destination and P2
executable. Optional remaining arguments select named workloads.

All paired allocation counts and bytes match on both platforms. In the
final six-permutation Linux run no workload exceeded the proposed P0
regression threshold. The macOS run flagged preparation for text encoder
and 1024-by-1024 matrix-vector product, p50 for 512-by-1024 matrix-vector
product and p95 for deep MLP. Targeted repetition is required to assess
reproducibility.

The targeted macOS rechecks reproduced an elevated text encoder preparation
time (76.958 µs versus 66.938 µs for P2 in the second recheck). The other
timing flags did not reproduce. Static construction previously computed the
same topological order twice. The final implementation retains the order
from graph validation for executor preparation. The static snapshot test
confirms unchanged schedules, lifetimes, outputs and resource estimates.

The `*-prepared-paired.json` reports compare the corrected candidate with
P0 and P2. The Linux patch SHA-256 is
`4f0f6baf03181f94978aabb6fe944708af51c5bd24373e480540af9bb66cd616`.
The runner records emitted standalone source hashes for each round.
The macOS prepared candidate reduces text encoder preparation to 80.126 µs
versus 93.083 µs for P0 and 86.000 µs for P2 in that same run. All allocation
counts, allocated bytes and emitted source hashes match. The text encoder
warm p50 was above the review threshold in this run.

The corrected Linux run also improves text encoder preparation (139.050 µs
versus 151.857 µs for P0 and 151.098 µs for P2). It preserves all measured
allocation counts, bytes and standalone source hashes. The flagged
256-element delay step was rechecked: p50 was 921.4 ns, versus 1003.8 ns for
P0 and 877.2 ns for P2. The increase relative to P2 was 44.2 ns, below
the 50 ns review threshold; p95 also stayed below the threshold.

The final macOS text encoder recheck (`macos-arm64-prepared-recheck.json`)
measured 96.896 µs preparation, versus 124.167 µs (P0) and 113.250 µs (P2).
The warm p50 was 530.250 µs, versus 531.063 µs and 531.354 µs. Its p95
was also below both comparison programs. Thus the warm timing flags did
not reproduce in the targeted rechecks after correcting preparation.

Across both corrected platform runs the 13 workloads retained exactly the
same warm allocation counts and allocated bytes. The standalone Rust source
SHA-256 hashes were identical for every workload across all three stages.
The static canonical graph/schedule/resource snapshot and full generated-code
conformance tests pass.
