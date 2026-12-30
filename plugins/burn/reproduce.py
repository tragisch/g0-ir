#!/usr/bin/env python3
"""Reproduce the Burn CPU evidence: train, export, run with the g0-ir CLI.

usage: python3 plugins/burn/reproduce.py OUT

From a clean checkout this trains the four reference models in Burn on the
CPU, captures them as G0-IR graphs into OUT and compares them with the
committed fixtures: byte for byte on macOS arm64, where the fixtures are
generated; elsewhere with the same structure and every number within
FIXTURE_DRIFT, because training on another CPU accumulates different
rounding. It then runs every graph with the release `g0-ir run` command,
which has no Burn dependency, against the Burn CPU outputs of this host. OUT/evidence.json records versions, provenance,
observed differences and informative timings (capture and prediction latency
measured separately). Needs only Cargo, Rust and Python 3 standard library.
"""

import json
import platform
import re
import subprocess
import sys
import time
from pathlib import Path

PLUGIN = Path(__file__).resolve().parent
ROOT = PLUGIN.parent.parent
MODELS = ("mlp", "cnn", "block", "block_masked")
# The prediction latency is the median of this many CLI calls per model.
RUNS = 5
# Bytes must match only on the host that generates the committed fixtures.
FIXTURE_HOST = ("Darwin", "arm64")
# Largest allowed absolute difference of any weight or expected value from
# the committed fixture on another host. Linux x86-64 (Burn 0.22.1, Rust
# 1.99.1) measured 1.4e-7 (mlp), 7.4e-6 (block, block_masked) and 3.0e-3
# (cnn, 2.6 % relative); 1e-2 leaves a factor of three. Training drift only:
# the g0-ir check against Burn on the same host keeps the fixture tolerance.
FIXTURE_DRIFT = 1e-2


def run(*args, cwd):
    return subprocess.run(args, cwd=cwd, check=True, capture_output=True, text=True)


def version(*args):
    return run(*args, cwd=ROOT).stdout.strip()


def literal(tensor):
    if tensor["dtype"] == "bool":
        return ",".join("true" if value else "false" for value in tensor["data"])
    return ",".join(repr(float(value)) for value in tensor["data"])


def parse(stdout, name):
    """Read `name (dtype [shape]): [values]` from `g0-ir run`."""
    match = re.search(rf"^{re.escape(name)} \((\w+) \[([\d, ]*)\]\): \[(.*)\]$", stdout, re.M)
    if not match:
        raise ValueError(f"no output {name} in {stdout!r}")
    shape = [int(d) for d in match[2].split(",") if d.strip()]
    return shape, [float(v) for v in match[3].split(",")]


def numbers(value):
    """Return the document with every number replaced by 0, and the numbers in order."""
    found = []

    def walk(item):
        if isinstance(item, bool) or item is None or isinstance(item, str):
            return item
        if isinstance(item, (int, float)):
            found.append(float(item))
            return 0
        if isinstance(item, list):
            return [walk(entry) for entry in item]
        return {key: walk(entry) for key, entry in item.items()}

    return walk(value), found


def fixture_drift(path, committed):
    """Compare a produced fixture with the committed one; return the largest difference."""
    produced, committed = (numbers(json.loads(text)) for text in (path.read_text(), committed.read_text()))
    if produced[0] != committed[0] or len(produced[1]) != len(committed[1]):
        raise SystemExit(f"{path.name} differs structurally from the committed fixture")
    drift = max((abs(a - b) for a, b in zip(produced[1], committed[1])), default=0.0)
    if not drift <= FIXTURE_DRIFT:
        raise SystemExit(f"{path.name} drifts {drift:.3g} from the committed fixture (limit {FIXTURE_DRIFT})")
    return drift


def main():
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    out = Path(sys.argv[1]).resolve()
    out.mkdir(parents=True, exist_ok=True)
    start = time.perf_counter()
    trained = run("cargo", "run", "--locked", "--release", "--example", "trained_fixtures", "--", str(out),
                  cwd=PLUGIN)
    training = time.perf_counter() - start
    capture = {name: value for name, value in re.findall(r"^(\w+): capture (\S+)$", trained.stderr, re.M)}
    run("cargo", "build", "--locked", "--release", "--bin", "g0-ir", cwd=ROOT)
    cli = ROOT / "target/release/g0-ir"
    exact = (platform.system(), platform.machine()) == FIXTURE_HOST
    models = {}
    for name in MODELS:
        drift = {}
        for suffix in (".json", "-expected.json"):
            produced, committed = out / f"{name}{suffix}", PLUGIN / f"tests/fixtures/{name}{suffix}"
            if exact:
                if produced.read_bytes() != committed.read_bytes():
                    raise SystemExit(f"{name}{suffix} differs from the committed fixture")
                drift[suffix] = 0.0
            else:
                drift[suffix] = fixture_drift(produced, committed)
        fixture = json.loads((out / f"{name}-expected.json").read_text())
        args = [str(cli), "run", str(out / f"{name}.json")]
        for tensor in fixture["inputs"]:
            args += ["--input", f"{tensor['name']}={literal(tensor)}"]
        latencies = []
        for _ in range(RUNS):
            begin = time.perf_counter()
            result = run(*args, cwd=ROOT)
            latencies.append(time.perf_counter() - begin)
        absolute, relative = fixture["tolerance"]["absolute"], fixture["tolerance"]["relative"]
        worst = 0.0
        for expected in fixture["outputs"]:
            shape, actual = parse(result.stdout, expected["name"])
            if shape != expected["shape"] or len(actual) != len(expected["data"]):
                raise SystemExit(f"{name}: output shape {shape} != {expected['shape']}")
            for a, b in zip(actual, expected["data"]):
                if not abs(a - b) <= absolute + relative * abs(b):
                    raise SystemExit(f"{name}: {a} differs from Burn's {b} beyond the tolerance")
                worst = max(worst, abs(a - b))
        models[name] = dict(model=fixture["model"], max_abs_difference=worst,
                            fixture_drift=dict(graph=drift[".json"], expected=drift["-expected.json"]),
                            capture=capture.get(name),
                            cli_latency_median_s=sorted(latencies)[RUNS // 2])
        print(f"{name}: matches Burn CPU, max |difference| {worst:.3g}")
    provenance = json.loads((out / "mlp-expected.json").read_text())["provenance"]
    evidence = dict(
        host=dict(system=platform.system(), machine=platform.machine(), platform=platform.platform()),
        rustc=version("rustc", "--version"), cargo=version("cargo", "--version"),
        provenance=provenance,
        fixtures="byte-identical" if exact else f"drift limit {FIXTURE_DRIFT} (not the fixture host)",
        tolerance=json.loads((out / "mlp-expected.json").read_text())["tolerance"],
        training_and_capture_s=training,
        timings_note="Informative only. Capture is measured inside the generator; "
                     "CLI latency includes process start and graph loading.",
        models=models,
    )
    (out / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n")
    print(f"evidence: {out / 'evidence.json'}")


if __name__ == "__main__":
    main()
