#!/usr/bin/env bash
# Run in the Linux checkout, including over a non-interactive SSH connection.
set -euo pipefail
cd "$(dirname "$0")/../.."
if [[ $(uname -sm) != "Linux x86_64" ]]; then
    echo "Expected a Linux x86_64 checkout" >&2
    exit 1
fi
git log -1 --oneline
changes=$(git status --porcelain)
if [[ -n $changes ]]; then
    printf 'Mantra release evidence requires a clean checkout.\n%s\n' "$changes" >&2
    exit 1
fi
export PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export CARGO_BUILD_JOBS=2 RUST_TEST_THREADS=2
export OMP_NUM_THREADS=1 TF_NUM_INTRAOP_THREADS=1 TF_NUM_INTEROP_THREADS=1

# Apply the same limits to Bazel subprocesses started by the Python tools.
mkdir -p target/linux/bin
cat > target/linux/bin/bazel <<'WRAPPER'
#!/bin/sh
if [ "$1" = --version ]; then exec "$G0_IR_BAZEL" "$@"; fi
exec "$G0_IR_BAZEL" --bazelrc="$G0_IR_RC" "$@"
WRAPPER
chmod +x target/linux/bin/bazel
export G0_IR_RC="$PWD/target/linux/limits.bazelrc"
G0_IR_BAZEL=$(command -v bazel)
export G0_IR_BAZEL
printf '%s\n' 'build --jobs=2' 'build --local_resources=memory=4096' > "$G0_IR_RC"
export PATH="$PWD/target/linux/bin:$PATH"

bazel --version
rustc --version
uv sync --locked --project plugins/pytorch --python 3.14
uv sync --locked --project plugins/tensorflow --python 3.12
python3 -m unittest discover -s tools
cargo test --locked --workspace --all-targets --no-fail-fast
bazel test //tools/testing/conformance/cross_framework:cross_framework_test \
    --nocache_test_results --test_output=all \
    --test_env=G0_IR_BACKEND_ROOT="$PWD" --test_env=G0_IR_REQUIRE_BACKENDS=1 \
    --test_env=OMP_NUM_THREADS --test_env=TF_NUM_INTRAOP_THREADS --test_env=TF_NUM_INTEROP_THREADS
python3 benchmarks/run.py --smoke
python3 -m tools.mantra.pilot --check-cargo
python3 -m tools.mantra.report --release target/mantra > target/mantra/release.md
diff -u docs/verification/traceability.md target/mantra/traceability.md
