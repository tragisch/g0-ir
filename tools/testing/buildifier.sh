#!/usr/bin/env bash
# Format or check all Bazel source files in this checkout, excluding ignored outputs.
set -euo pipefail
cd "$(dirname "$0")/../.."
mode=${1:-check}
case "$mode" in
    check|fix) ;;
    *) echo "usage: $0 [check|fix]" >&2; exit 2 ;;
esac
files=()
while IFS= read -r -d '' file; do
    [[ -f "$file" ]] || continue
    files+=("$PWD/$file")
done < <(git ls-files --cached --others --exclude-standard -z -- \
    ':(glob)**/BUILD' ':(glob)**/BUILD.bazel' ':(glob)**/MODULE.bazel' ':(glob)**/REPO.bazel' \
    ':(glob)**/WORKSPACE' ':(glob)**/WORKSPACE.bazel' ':(glob)**/*.bzl')
bazel run --lockfile_mode=error -- @buildifier_prebuilt//:buildifier -mode="$mode" "${files[@]}"
