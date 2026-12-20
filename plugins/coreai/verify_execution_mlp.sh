#!/usr/bin/env bash
set -euo pipefail

runfiles_root="${RUNFILES_DIR:?RUNFILES_DIR is required}/${TEST_WORKSPACE:-g0-ir}"
temporary_directory="$(mktemp -d "${TMPDIR:-/tmp}/g0-ir-coreai.XXXXXX")"
trap 'rm -rf "$temporary_directory"' EXIT

if command -v uv >/dev/null 2>&1; then
  uv_command="$(command -v uv)"
elif [[ -x /opt/homebrew/bin/uv ]]; then
  uv_command=/opt/homebrew/bin/uv
else
  echo "uv is required for the Core AI verification environment" >&2
  exit 1
fi

export DEVELOPER_DIR="${DEVELOPER_DIR:-/Applications/Xcode-beta.app/Contents/Developer}"
export UV_PROJECT_ENVIRONMENT="$temporary_directory/venv"
# g0-ir finds g0-ir-coreai on PATH.
export PATH="$runfiles_root/plugins/coreai:$PATH"
"$runfiles_root/crates/g0-ir/g0-ir" coreai "$runfiles_root/crates/g0-ir/tests/fixtures/execution_mlp.g0-ir.json" > "$temporary_directory/execution_mlp.py"
"$uv_command" run --project "$runfiles_root/plugins/coreai" --python 3.13 "$temporary_directory/execution_mlp.py" "$temporary_directory/execution_mlp.aimodel"
"$uv_command" run --project "$runfiles_root/plugins/coreai" --python 3.13 python "$runfiles_root/plugins/coreai/verify_execution_mlp.py" "$temporary_directory/execution_mlp.aimodel"
