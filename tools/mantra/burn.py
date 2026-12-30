"""Collect the explicitly selected, isolated Burn frontend module."""
from datetime import datetime, timezone
import csv
import io
import json
import os
from pathlib import Path
import platform
import shutil
import subprocess
import tempfile
import tomllib

from tools.testing.native_tests import collect, test_owners

PREFIX = "//plugins/burn:"
OWNERS = {
    "plugins/burn/tests/capture_test.rs": {PREFIX + "capture_test"},
    "plugins/burn/tests/operations_test.rs": {PREFIX + "operations_test"},
    "plugins/burn/tests/parameters_test.rs": {PREFIX + "parameters_test"},
    "plugins/burn/tests/trained_test.rs": {PREFIX + "trained_test"},
}
LABEL = "burn:release"
MODELS = ("mlp", "cnn", "block", "block_masked")
# One pinned verdict per model and backend; rejections name their reason.
CUBECL = {"mlp": None, "cnn": "does not support Conv2D",
          "block": None, "block_masked": "Less and Where are supported only as"}
COREAI = {name: None for name in MODELS}
COMPUTE = ("cpu", "gpu")
BURN = "0.22.1"


def command(root, *args, **kwargs):
    return subprocess.check_output(args, cwd=root, text=True, **kwargs)


def release_library(root):
    """Locked Cargo build, Burn pin, licenses and a core lockfile free of Burn."""
    plugin = root / "plugins/burn"
    command(plugin, "cargo", "test", "--locked", "--release")
    manifest = tomllib.loads((plugin / "Cargo.toml").read_text())
    if manifest["package"]["rust-version"] != "1.95":
        raise ValueError("Burn frontend minimum compiler changed")
    for name in ("burn", "burn-capture", "burn-ir"):
        spec = manifest["dependencies"][name]
        version = spec if isinstance(spec, str) else spec["version"]
        if version != f"={BURN}":
            raise ValueError(f"{name} is not pinned to ={BURN}")
    if manifest["dependencies"]["burn"]["features"] != ["std", "capture", "extension", "flex"]:
        raise ValueError("Burn library features changed")
    for lock in (plugin / "Cargo.lock", plugin / "bazel-deps/Cargo.lock"):
        packages = {p["name"]: p["version"] for p in tomllib.loads(lock.read_text())["package"]}
        if packages.get("burn") != BURN or packages.get("burn-capture") != BURN:
            raise ValueError(f"{lock}: Burn {BURN} is not locked")
    core = tomllib.loads((root / "Cargo.lock").read_text())["package"]
    if any(p["name"].startswith("burn") for p in core):
        raise ValueError("the core lockfile contains a Burn package")
    metadata = json.loads(command(plugin, "cargo", "metadata", "--locked", "--format-version=1"))
    rows = sorted((p["name"], p["version"], p.get("license") or "", p.get("license_file") or "")
                  for p in metadata["packages"] if p["source"])
    stream = io.StringIO()
    writer = csv.writer(stream, lineterminator="\n")
    writer.writerow(("crate", "version", "license", "license_file"))
    writer.writerows(rows)
    if (plugin / "dependency-licenses.csv").read_text() != stream.getvalue():
        raise ValueError("plugins/burn/dependency-licenses.csv is stale")
    if any(not license and not license_file for _, _, license, license_file in rows):
        raise ValueError("a Burn dependency declares no license")


def close(actual, fixture):
    """Compare one output with the Burn CPU oracle under the fixture's tolerance."""
    expected = fixture["outputs"][0]
    absolute, relative = fixture["tolerance"]["absolute"], fixture["tolerance"]["relative"]
    if actual["shape"] != expected["shape"] or len(actual["data"]) != len(expected["data"]):
        raise ValueError(f"{fixture['name']}: shape {actual['shape']} != {expected['shape']}")
    worst = max(abs(a - b) for a, b in zip(actual["data"], expected["data"]))
    for a, b in zip(actual["data"], expected["data"]):
        if not abs(a - b) <= absolute + relative * abs(b):
            raise ValueError(f"{fixture['name']}: {a} differs from {b} beyond the tolerance")
    return worst


def native_comparison(root, evidence):
    """Burn Metal with fusion, CubeCL and native Core AI against the Burn CPU oracle."""
    if (platform.system(), platform.machine()) != ("Darwin", "arm64"):
        raise ValueError("the native Burn comparison requires macOS arm64")
    plugin = root / "plugins/burn"
    fixtures = {name: json.loads((plugin / f"tests/fixtures/{name}-expected.json").read_text())
                for name in MODELS}
    command(root / "plugins/cubecl", "bazel", "build", "-c", "opt", "--lockfile_mode=error",
            "//:g0-ir-cubecl", "//:g0-ir-cubecl-run")
    command(root, "bazel", "build", "-c", "opt", "--lockfile_mode=error", "//crates/g0-ir:g0-ir",
            "//plugins/coreai:g0-ir-coreai", "//plugins/coreai:native_runner")
    cli = root / "bazel-bin/crates/g0-ir/g0-ir"
    coreai = root / "bazel-bin/plugins/coreai"
    cubecl = root / "plugins/cubecl/bazel-bin"
    env = dict(os.environ, PATH=os.pathsep.join((str(cubecl), str(coreai), os.environ.get("PATH", ""))))
    env.setdefault("DEVELOPER_DIR", "/Applications/Xcode.app/Contents/Developer")
    uv = shutil.which("uv") or "/opt/homebrew/bin/uv"
    rows = []
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        metal = folder / "metal.json"
        command(plugin, "cargo", "run", "--locked", "--release", "--features", "metal",
                "--example", "burn_native", "--", str(metal))
        metal = json.loads(metal.read_text())
        if "Metal" not in metal["device"]:
            raise ValueError(f"Burn ran on {metal['device']}")
        for name, fixture in fixtures.items():
            output = dict(fixture["outputs"][0], data=metal["outputs"][name][0])
            rows.append(dict(model=name, backend="burn-metal-fusion", graph="burn",
                             verdict="accepted", max_abs=close(output, fixture)))
        for name, fixture in fixtures.items():
            graph = plugin / f"tests/fixtures/{name}.json"
            tensors = [{key: tensor[key] for key in ("dtype", "shape", "data")} for tensor in fixture["inputs"]]
            inputs = folder / f"{name}-inputs.json"
            inputs.write_text(json.dumps([tensors]))
            named = folder / f"{name}-named.json"
            named.write_text(json.dumps({tensor["name"]: {key: tensor[key] for key in ("dtype", "shape", "data")}
                                         for tensor in fixture["inputs"]}))
            for mode in ("optimized", "unoptimized"):
                flags = [] if mode == "optimized" else ["--no-optimize"]
                checked = subprocess.run([str(cli), "cubecl", str(graph), *flags], cwd=root, env=env,
                                         capture_output=True, text=True)
                reason = CUBECL[name]
                if reason is None:
                    if checked.returncode:
                        raise ValueError(f"CubeCL rejected {name}: {checked.stderr}")
                    result = json.loads(command(root, str(cubecl / "g0-ir-cubecl-run"), str(graph),
                                                "--inputs", str(inputs), *flags, env=env))
                    rows.append(dict(model=name, backend="cubecl-metal", graph=mode, verdict="accepted",
                                     max_abs=close(result[0][0], fixture)))
                else:
                    if not checked.returncode or checked.stdout or reason not in checked.stderr:
                        raise ValueError(f"CubeCL verdict for {name} changed: {checked}")
                    rows.append(dict(model=name, backend="cubecl-metal", graph=mode,
                                     verdict="rejected", reason=checked.stderr.strip().splitlines()[0].replace(f"{root}/", "")))
                script = folder / f"{name}-{mode}.py"
                script.write_text(command(root, str(cli), "coreai", str(graph), *flags, env=env))
                model = folder / f"{name}-{mode}.aimodel"
                command(root, uv, "run", "--project", "plugins/coreai", "--python", "3.13",
                        str(script), str(model), env=env)
                for compute in COMPUTE:
                    result = json.loads(command(root, str(coreai / "g0-ir-coreai-run"), str(model), name,
                                                str(named), "--compute", compute, env=env,
                                                stderr=subprocess.DEVNULL))
                    rows.append(dict(model=name, backend=f"coreai-{compute}", graph=mode, verdict="accepted",
                                     max_abs=close(result, fixture)))
    if evidence is not None:
        evidence.mkdir(parents=True, exist_ok=True)
        (evidence / "native-comparison.json").write_text(json.dumps(dict(
            utc_date=datetime.now(timezone.utc).isoformat(), burn=BURN, device=metal["device"],
            host=platform.platform(), rows=rows), indent=2) + "\n")
    return rows


def import_example(root, evidence):
    """Train, export and run with the g0-ir CLI from the documented single command."""
    with tempfile.TemporaryDirectory() as tmp:
        out = Path(tmp)
        command(root, "python3", "plugins/burn/reproduce.py", str(out))
        report = json.loads((out / "evidence.json").read_text())
        if set(report["models"]) != set(MODELS) or report["provenance"]["burn"] != BURN:
            raise ValueError(f"incomplete Burn example evidence: {report}")
        if evidence is not None:
            evidence.mkdir(parents=True, exist_ok=True)
            (evidence / "example-evidence.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def results(root, enabled, tests):
    now = datetime.now(timezone.utc).isoformat()
    targets = {}
    if enabled:
        plugin = root / "plugins/burn"
        actual = {f"plugins/burn/{path}": {PREFIX + label.split(":", 1)[1] for label in labels}
                  for path, labels in test_owners(plugin).items()}
        if actual != OWNERS:
            raise ValueError(f"Burn test ownership mismatch: {actual}")
        with tempfile.TemporaryDirectory() as tmp:
            events = Path(tmp) / "events.jsonl"
            subprocess.run(["bazel", "test", "--lockfile_mode=error", "--nocache_test_results",
                            "--test_arg=--show-output", "--test_arg=--color=never",
                            f"--build_event_json_file={events}",
                            *sorted({label.replace(PREFIX, "//:") for labels in OWNERS.values() for label in labels})],
                           cwd=plugin, check=True)
            with events.open() as stream:
                native, errors = collect(stream)
            if errors:
                raise ValueError(f"Burn tests: {errors}")
        targets.update({PREFIX + label.split(":", 1)[1]: row for label, row in native.items()})
        release_library(root)
        if (platform.system(), platform.machine()) == ("Darwin", "arm64"):
            native_comparison(root, root / "evidence/burn/native")
            native_case = {"status": "passed"}
        else:
            native_case = dict(status="skipped", reason="Burn Metal, CubeCL and Core AI require macOS arm64")
        import_example(root, root / "evidence/burn/example")
        targets[LABEL] = dict(utc_date=now, cases={"release_library": {"status": "passed"},
                                                   "import_example": {"status": "passed"},
                                                   "native_comparison": native_case})
    else:
        for label in {label for label, _ in tests if label.startswith(PREFIX) or label == LABEL}:
            targets[label] = dict(utc_date=now, cases={
                name: dict(status="skipped", reason="Requires --burn")
                for suite, name in tests if suite == label})
    return targets
