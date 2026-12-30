"""Collect optional native Core AI verification separately from portable libtest."""

import csv
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import platform
import statistics
import subprocess


LABEL = "coreai:native"
TARGET = "//plugins/coreai:native_runtime_test"


def native_build(log):
    assert "runner framing, retry, specialization and errors: passed" in log


def native_conformance(log):
    for marker in ("native corpus: 29 accepted, 11 rejected", "native float16 transpose: passed",
                   "native bfloat16 transpose: passed", "native int32 Gather: passed",
                   "native inline/external FP32, missing and corrupt packages: passed",
                   "native concrete ONNX attention: A/B/C/A passed"):
        assert marker in log, marker


def native_session(log):
    assert "1000 alternating calls, 32 concurrent requests, independent outputs and sessions, validation and close passed" in log
    assert 'Core AI execution error: CoreAIError(kind: Missing value, message: "input")' in log
    assert "Core AI runtime failure and retry on the same prepared session: passed" in log


def native_specialization(log):
    assert "runner framing, retry, specialization and errors: passed" in log


def native_dynamic(log):
    for marker in ("Core AI dynamic session: one preparation, storage per binding (1x3, 4x7, 1x3), rejection before writes and close passed",
                   "native dynamic onnx transformer: A/B/C/A in one session passed",
                   "native dynamic torch-onnx transformer: A/B/C/A in one session passed",
                   "native dynamic attention: conflicting binding rejected, same session retried"):
        assert marker in log, marker


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def portable_evidence(root, directory):
    """Check the authorized Linux snapshot's source identity and portable checks."""
    log = (directory / "linux-final.log").read_text()
    for path in ("plugins/coreai/native/PreparedSession.swift", "plugins/coreai/native/Tensor.swift",
                 "plugins/coreai/BUILD.bazel", "crates/g0-ir/BUILD.bazel"):
        assert f"{digest(root / path)}  {path}" in log, path
    assert "5 tests pass." in log
    assert "test result: ok. 1 passed; 0 failed" in log
    assert "test result: ok. 10 passed; 0 failed" in log
    assert "//plugins/coreai:native_runner" in log and "didn't satisfy constraints" in log


def benchmark_evidence(root, directory):
    """Check the recorded case identities, current artifact hashes and raw samples."""
    metadata = json.loads((directory / "metadata.json").read_text())
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=root, text=True).strip()
    assert metadata["revision"] == revision
    assert metadata["rounds"] == 4 and metadata["warm_samples_per_round"] == 100
    for name, value in metadata["source_hashes"].items():
        assert digest(root / name) == value, name
    for name, value in metadata["fixture_hashes"].items():
        assert digest(directory / name) == value, name
    assert digest(root / "bazel-bin/plugins/coreai/g0-ir-coreai-bench") == metadata["native_binary_sha256"]
    assert digest(root / "plugins/cubecl/bazel-bin/g0-ir-cubecl-bench") == metadata["cubecl_binary_sha256"]
    with (directory / "summary.csv").open() as stream:
        records = list(csv.DictReader(stream))
    fixtures = {"dense1", "dense32", "dense128", "dense256", "mlp", "attention1x3", "attention2x1", "attention4x7"}
    engines = set(metadata["engines"])
    assert {"native_cpu", "native_auto", "python_auto", "python_cpu", "cubecl", "rust"} <= engines
    available = json.loads(subprocess.check_output([root / "bazel-bin/plugins/coreai/g0-ir-coreai-run", "--available-compute"], text=True))
    assert {"native_" + kind for kind in available} == {e for e in engines if e.startswith("native_")}
    pairs = {(r["fixture"], r["engine"]) for r in records}
    assert pairs == {(f, e) for f in fixtures for e in engines} and len(records) == len(pairs)
    for record in records:
        fixture, engine = record["fixture"], record["engine"]
        warm = []
        for round_index in range(4):
            path = directory / fixture / f"{engine}-{round_index}.txt"
            rows = [line.split(",") if engine == "cubecl" else line.split() for line in path.read_text().splitlines()]
            index, duration, error = (3, 4, 6) if engine == "cubecl" else (0, 1, 2)
            assert [int(r[index]) for r in rows] == list(range(111)), path
            assert all(math.isfinite(float(r[error])) and int(r[duration]) > 0 for r in rows), path
            if engine.startswith("native_"):
                assert len({tuple(r[4:8]) for r in rows}) == 1, path
            warm.extend(int(r[duration]) / 1000 for r in rows[11:])
        warm.sort()
        assert len(warm) == int(record["samples"]) == 400
        assert statistics.median(warm) == float(record["p50_us"])
        assert warm[379] == float(record["p95_us"]) and warm[395] == float(record["p99_us"])


def results(root, enabled, benchmark, tests):
    selected = {name for label, name in tests if label == LABEL}
    now = datetime.now(timezone.utc).isoformat()
    cases = {name: dict(status="skipped", reason="Requires --coreai-native on macOS ARM64") for name in selected}
    if enabled:
        if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
            raise ValueError("--coreai-native requires native macOS arm64")
        subprocess.run(["bazel", "test", "-c", "opt", "--lockfile_mode=error", "--nocache_test_results",
                        f"--test_env=G0_IR_BACKEND_ROOT={root}", TARGET], cwd=root, check=True)
        log = (root / "bazel-testlogs/plugins/coreai/native_runtime_test/test.log").read_text()
        for check in (native_build, native_conformance, native_session, native_specialization, native_dynamic):
            check(log)
            cases[check.__name__] = dict(status="passed")
        if benchmark is not None:
            benchmark_evidence(root, benchmark)
            cases["benchmark_evidence"] = dict(status="passed")
            if (benchmark / "linux-final.log").exists():
                portable_evidence(root, benchmark)
                cases["portable_evidence"] = dict(status="passed")
            else:
                cases["portable_evidence"] = dict(status="skipped", reason="Linux snapshot evidence unavailable")
        else:
            cases["benchmark_evidence"] = dict(status="skipped", reason="Supply --coreai-benchmark-evidence=PATH for the measured artifacts")
            cases["portable_evidence"] = dict(status="skipped", reason="Supply the directory with Linux snapshot evidence")
    return {LABEL: dict(utc_date=now, cases=cases)}
