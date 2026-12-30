#!/bin/bash
set -euo pipefail

runfiles="${TEST_SRCDIR}/${TEST_WORKSPACE}"
root="${G0_IR_BACKEND_ROOT:?Set G0_IR_BACKEND_ROOT to the checkout with the Core AI Python environment}"
python="$root/plugins/coreai/.venv/bin/python"
if [[ ! -x "$python" ]]; then
    echo "Missing Core AI authoring environment: $python" >&2
    exit 1
fi

exec "$python" -B "$runfiles/plugins/coreai/native/verify.py" \
    --root "$runfiles" \
    --cli "$runfiles/crates/g0-ir/g0-ir" \
    --emitter "$runfiles/plugins/coreai/g0-ir-coreai" \
    --runner "$runfiles/plugins/coreai/g0-ir-coreai-run" \
    --session-test "$runfiles/plugins/coreai/native/session-tests"
