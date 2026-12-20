#!/bin/sh
# Run the frozen consumer without a G0-IR checkout, Cargo cache or build outputs.
set -eu
cd "$(dirname "$0")"
dir=$(mktemp -d)
trap 'rm -rf -- "$dir"' EXIT
export CARGO_HOME="$dir/home" CARGO_TARGET_DIR="$dir/target"
mkdir "$CARGO_HOME"
cp Cargo.toml Cargo.lock "$dir/"
cp -R src "$dir/"
case "$*" in
    "")
        cp -R registry "$dir/"
        cat > "$CARGO_HOME/config.toml" <<'EOF'
[source.crates-io]
replace-with = "staged"
[source.staged]
local-registry = "registry"
EOF
        ;;
    --published)
        (cd "$dir" && cargo +1.99.1 fetch --locked)
        ;;
    *) echo "usage: sh reproduce.sh [--published]" >&2; exit 2 ;;
esac
cd "$dir"
for version in 1.85.0 1.99.1; do
    rustc "+$version" --version
    cargo "+$version" run --frozen --bin consumer
    cargo "+$version" run --frozen --bin independent
done
