#!/usr/bin/env bash
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
REPO_ROOT="$(cd "$SCRIPT_DIR/../.." && pwd)"
OUTPUT="$REPO_ROOT/target/examples/pytorch_tinymodel"
PYTHON="$REPO_ROOT/plugins/pytorch/.venv/bin/python"
G0_IR="$REPO_ROOT/target/debug/g0-ir"
mkdir -p "$OUTPUT"

"$PYTHON" "$REPO_ROOT/plugins/pytorch/export.py" \
  --model-script "$SCRIPT_DIR/tiny_model.py" \
  -o "$OUTPUT/tinymodel.g0-ir.json"

(cd "$REPO_ROOT" && cargo build --locked --quiet -p g0-ir -p g0-ir-coreai --bins)
"$G0_IR" check "$OUTPUT/tinymodel.g0-ir.json"
"$G0_IR" run "$OUTPUT/tinymodel.g0-ir.json" --weights "$OUTPUT"
"$G0_IR" rust "$OUTPUT/tinymodel.g0-ir.json" --weights "$OUTPUT" > "$OUTPUT/tinymodel.rs"
"$G0_IR" coreai "$OUTPUT/tinymodel.g0-ir.json" --weights "$OUTPUT" > "$OUTPUT/tinymodel_coreai.py"
"$G0_IR" dot "$OUTPUT/tinymodel.g0-ir.json" > "$OUTPUT/tinymodel.dot"

printf 'Generated model and code in %s\n' "$OUTPUT"
