#!/bin/sh
set -eu
root="${TEST_SRCDIR}/${TEST_WORKSPACE}"
backend_root="${G0_IR_BACKEND_ROOT:-}"
python="${backend_root}/plugins/tensorflow/.venv/bin/python"
if [ -z "$backend_root" ] || [ ! -x "$python" ]; then
    if [ -n "${G0_IR_REQUIRE_BACKENDS:-}" ]; then
        echo "TensorFlow environment required; set G0_IR_BACKEND_ROOT" >&2
        exit 1
    fi
    echo "Skipping cross-framework tests: set G0_IR_BACKEND_ROOT to the checkout with plugin environments."
    exit 0
fi
export G0_IR_BIN="$root/crates/g0-ir/g0-ir"
export G0_IR_PLUGIN_BIN_DIRS="$root/plugins/pytorch:$root/plugins/tensorflow"
exec "$python" -m unittest discover -s "$root/tools/testing/conformance/cross_framework" -v
