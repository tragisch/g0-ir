"""Collect the explicitly selected, isolated native Metal module."""
from datetime import datetime, timezone
import csv
import math
import json
import os
from pathlib import Path
import platform
import subprocess
import tempfile

from tools.testing.native_tests import collect, test_owners

PREFIX = "//plugins/cubecl:"
OWNERS = {
    "plugins/cubecl/tests/profile_test.rs": {PREFIX + "profile_test"},
    "plugins/cubecl/tests/session_test.rs": {PREFIX + "session_test"},
    "plugins/cubecl/tests/scan_test.rs": {PREFIX + "scan_test"},
    "plugins/cubecl/src/smoke.rs": {PREFIX + "metal_smoke_test"},
}
LABEL = "cubecl:release"


def command(root, *args, **kwargs):
    return subprocess.check_output(args, cwd=root, text=True, **kwargs)


def release_plugin(root):
    plugin = root / "plugins/cubecl"
    command(plugin, "bazel", "build", "-c", "opt", "--lockfile_mode=error",
            "//:g0-ir-cubecl", "//:g0-ir-cubecl-run", "//:g0-ir-cubecl-bench")
    command(plugin, "cargo", "test", "--locked", "--release")
    command(root, "bazel", "build", "--lockfile_mode=error", "//crates/g0-ir:g0-ir")
    output, = command(root, "bazel", "cquery", "--lockfile_mode=error",
                       "//crates/g0-ir:g0-ir", "--output=files").splitlines()
    cli = root / output
    binary = plugin / "bazel-bin/g0-ir-cubecl"
    runner = plugin / "bazel-bin/g0-ir-cubecl-run"
    env = dict(os.environ, PATH=str(binary.parent) + os.pathsep + os.environ.get("PATH", ""))
    profile = json.loads(command(root, str(cli), "capabilities", "cubecl", env=env))
    assert profile == json.loads(command(plugin, str(binary), "--capabilities"))
    assert "device=Apple" in command(plugin, str(binary), "--smoke")
    for args, run_env in (((str(binary), "--smoke", "65535"), env),
                          ((str(cli), "capabilities", "cubecl"), dict(env, PATH=""))):
        failed = subprocess.run(args, cwd=root, env=run_env, capture_output=True, text=True)
        assert failed.returncode and not failed.stdout and failed.stderr, failed
    fixture = root / "crates/g0-ir/tests/fixtures/runtime-attention.json"
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        graph = folder / "graph.json"
        graph.write_text(command(root, str(cli), "json", str(fixture), "--shape", "X=1,3,4", "--shape", "V=1,3,4"))
        bundle = folder / "prepared"
        command(root, str(cli), "cubecl", str(graph), "--out", str(bundle), "--no-optimize", "--", "--bundle", env=env)
        inputs = folder / "inputs.json"
        tensor = {"dtype": "float32", "shape": [1, 3, 4], "data": [i / 10 - 1 for i in range(12)]}
        zero = dict(tensor, data=[0] * 12)
        inputs.write_text(json.dumps([[tensor, tensor], [zero, zero]]))
        output = json.loads(command(root, str(runner), str(bundle / "graph.json"), "--inputs", str(inputs), "--no-optimize"))
        expected = [float(v) for v in (fixture.parent / "runtime-attention-ort.txt").read_text().splitlines()[0].split()]
        assert len(output) == 2 and output[0][0]["shape"] == [1, 3, 4]
        assert len(output[0][0]["data"]) == len(expected)
        assert all(abs(a - b) <= 1e-5 + 1e-5 * abs(b) for a, b in zip(output[0][0]["data"], expected))
        assert output[1][0]["data"] == [0] * 12
        body = json.loads(graph.read_text())
        body["outputs"] = body["inputs"]
        scan = folder / "scan.json"
        scan.write_text(json.dumps({"runtime_version": 2, "name": "scan",
                                    "inputs": ["initial", "sequence"], "outputs": ["final", "samples"],
                                    "length": 1, "body": body}))
        assert command(root, str(cli), "check", str(scan)) == "ok\n"
        # Runtime version 1 passes through the plugin unchanged and runs several
        # shapes in one runner session.
        assert command(root, str(cli), "cubecl", str(fixture), env=env) == fixture.read_text()
        shapes = [[1, 3, 4], [2, 5, 4], [1, 3, 4]]
        calls = [[dict(tensor, shape=s, data=[i / 10 - 1 for i in range(s[0] * s[1] * 4)])] * 2 for s in shapes]
        inputs.write_text(json.dumps(calls))
        output = json.loads(command(root, str(runner), str(fixture), "--inputs", str(inputs)))
        assert [call[0]["shape"] for call in output] == shapes
        assert all(abs(a - b) <= 1e-5 + 1e-5 * abs(b) for a, b in zip(output[0][0]["data"], expected))
        assert output[2] == output[0]
        # Runtime version 2: the plugin checks the body against the concrete
        # profile and passes the program on unchanged; the runner needs an
        # explicit budget.
        assert command(root, str(cli), "cubecl", str(scan), env=env).strip() == scan.read_text().strip()
        rnn = root / "plugins/cubecl/tests/fixtures/custom-rnn.json"
        assert command(root, str(cli), "cubecl", str(rnn), env=env).strip() == rnn.read_text().strip()
        sequence = [((i * 7) % 19) / 9 - 1 for i in range(26)]
        inputs.write_text(json.dumps([[{"dtype": "float32", "shape": [1, 2], "data": [0.2, -0.3]},
                                       {"dtype": "float32", "shape": [13, 1, 2], "data": sequence}]]))
        missing = subprocess.run([str(runner), str(rnn), "--inputs", str(inputs)], cwd=root, env=env, capture_output=True, text=True)
        assert missing.returncode and not missing.stdout and "--budget" in missing.stderr, missing
        short = subprocess.run([str(runner), str(rnn), "--inputs", str(inputs), "--budget", "12"], cwd=root, env=env, capture_output=True, text=True)
        assert short.returncode and not short.stdout and "budget" in short.stderr, short
        output = json.loads(command(root, str(runner), str(rnn), "--inputs", str(inputs), "--budget", "13"))
        reference = command(root, str(cli), "run", str(rnn), "--shape", "H0=1,2", "--shape", "X=13,1,2",
                            "--input", "H0=0.2,-0.3", "--input", "X=" + ",".join(map(str, sequence)))
        expected = [[float(v) for v in line.split(": ", 1)[1].strip("[]").split(",")] for line in reference.splitlines()]
        assert [t["shape"] for t in output[0]] == [[1, 2], [13, 1, 2]], output
        for tensor, values in zip(output[0], expected):
            assert len(tensor["data"]) == len(values)
            assert all(abs(a - b) <= 1e-5 + 1e-5 * abs(b) for a, b in zip(tensor["data"], values)), (tensor, values)


def benchmark_artifacts(root):
    """Measure and check fresh deterministic workloads without archived inputs."""
    plugin = root / "plugins/cubecl"
    benchmark = plugin / "bazel-bin/g0-ir-cubecl-bench"
    attention = root / "crates/g0-ir/tests/fixtures/runtime-attention.json"
    cases = (
        ("128x512x256", "unfused1", 3, ()),
        ("128x512x256", "auto", 1, ()),
        ("128x512x256", "auto-resident", 1, ()),
        ("mlp", "unfused1", 6, ()),
        ("mlp", "auto", 2, ()),
        ("attention", "unfused1", 5, (attention,)),
        ("attention", "auto", 5, (attention,)),
    )
    fields = ("case", "variant", "round", "sample", "ns", "setup_ns", "max_error",
              "buffers", "bytes", "constant_bytes", "dispatches", "input_bytes",
              "output_bytes", "output_reads")
    intervals = ("upload_ns", "dispatch_ns", "sync_ns", "read_ns")
    archive = root / "evidence/cubecl/runs"
    archive.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="release-", dir=archive))
    measured = {}
    for case, variant, dispatches, extra in cases:
        resident = variant.endswith("-resident")
        columns = fields + intervals if resident else fields
        output = command(plugin, str(benchmark), case, variant, "0", *map(str, extra))
        rows = list(csv.reader(output.splitlines()))
        if len(rows) != 111 or any(len(row) != len(columns) for row in rows):
            raise ValueError(f"{case}/{variant}: incomplete benchmark samples")
        resources = None
        for i, row in enumerate(rows):
            sample = dict(zip(columns, row))
            numbers = {key: int(sample[key]) for key in columns[3:] if key != "max_error"}
            if (row[:3] != [case, variant, "0"] or numbers["sample"] != i
                    or numbers["ns"] <= 0 or numbers["setup_ns"] <= 0
                    or not math.isfinite(float(sample["max_error"])) or float(sample["max_error"]) < 0
                    or numbers["dispatches"] != dispatches or numbers["buffers"] <= 0
                    or numbers["bytes"] <= 0 or numbers["constant_bytes"] <= 0
                    or numbers["output_bytes"] <= 0 or numbers["output_reads"] <= 0
                    or (numbers["input_bytes"] != 0 if resident and i else numbers["input_bytes"] <= 0)):
                raise ValueError(f"{case}/{variant}: invalid sample {i}")
            current = tuple(numbers[key] for key in
                            ("buffers", "bytes", "constant_bytes", "output_bytes", "output_reads"))
            if resources is not None and current != resources:
                raise ValueError(f"{case}/{variant}: resources changed across calls")
            resources = current
        measured[case, variant] = resources
        with (run / f"{case}-{variant}.csv").open("w", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(columns)
            writer.writerows(rows)

    for case in ("128x512x256", "mlp", "attention"):
        baseline, optimized = measured[case, "unfused1"], measured[case, "auto"]
        if optimized[0] > baseline[0] or optimized[1] > baseline[1] or optimized[2:] != baseline[2:]:
            raise ValueError(f"{case}: incompatible fusion or transfer accounting")
    if measured["128x512x256", "auto-resident"] != measured["128x512x256", "auto"]:
        raise ValueError("resident path changed resource accounting")
    metadata = dict(revision=command(root, "git", "rev-parse", "HEAD").strip(),
                    platform=platform.platform(), device=command(plugin, str(plugin / "bazel-bin/g0-ir-cubecl"), "--smoke").strip(),
                    samples_per_case=111, configurations=len(cases), warm_samples_per_case=100)
    (run / "metadata.json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(f"Fresh CubeCL benchmark evidence: {run}")


def results(root, enabled, tests):
    now = datetime.now(timezone.utc).isoformat()
    targets = {}
    if enabled:
        if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
            raise ValueError("--cubecl requires native macOS arm64")
        plugin = root / "plugins/cubecl"
        actual = {f"plugins/cubecl/{path}": {PREFIX + label.split(":", 1)[1] for label in labels}
                  for path, labels in test_owners(plugin).items()}
        if actual != OWNERS:
            raise ValueError(f"CubeCL test ownership mismatch: {actual}")
        with tempfile.TemporaryDirectory() as tmp:
            events = Path(tmp) / "events.jsonl"
            subprocess.run(["bazel", "test", "-c", "opt", "--lockfile_mode=error",
                            "--nocache_test_results", "--test_arg=--show-output", "--test_arg=--color=never",
                            f"--build_event_json_file={events}", *sorted({label.replace(PREFIX, "//:") for labels in OWNERS.values() for label in labels})], cwd=plugin, check=True)
            with events.open() as stream:
                native, errors = collect(stream)
            if errors:
                raise ValueError(f"CubeCL native tests: {errors}")
        targets.update({PREFIX + label.split(":", 1)[1]: row for label, row in native.items()})
        cases = {}
        for check in (release_plugin, benchmark_artifacts):
            check(root)
            cases[check.__name__] = {"status": "passed"}
        targets[LABEL] = dict(utc_date=now, cases=cases)
    else:
        for label in {label for label, _ in tests if label.startswith(PREFIX) or label == LABEL}:
            targets[label] = dict(utc_date=now, cases={name: dict(status="skipped", reason="Requires --cubecl on native macOS arm64") for suite, name in tests if suite == label})
    return targets
