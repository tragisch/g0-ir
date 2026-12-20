"""Run G0-IR's Bazel suite and record individual stable libtest results."""
import argparse
from collections import Counter
import json
import os
from pathlib import Path
import platform
import re
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET
from urllib.parse import unquote, urlsplit

ROOT = Path(os.environ.get("BUILD_WORKSPACE_DIRECTORY", Path(__file__).resolve().parents[2])).resolve()
REPORT = ROOT / "target/native-tests.json"


def enter_checkout():
    """Resolve relative CLI paths in the checkout when invoked with bazel run."""
    if "BUILD_WORKSPACE_DIRECTORY" in os.environ:
        os.chdir(ROOT)


def parse_log(log):
    """Check libtest's case lines against its summary before interpreting skips."""
    cases = {}
    counts = Counter()
    for name, result, reason in re.findall(
            r"^test (\S+) \.\.\. (ok|FAILED|ignored)(?:, (.*))?$", log, re.M):
        if name in cases:
            raise ValueError(f"duplicate test {name}")
        counts[result] += 1
        cases[name] = {"status": {"ok": "passed", "FAILED": "failed", "ignored": "ignored"}[result]}
        if reason:
            cases[name]["reason"] = reason
    summary = re.findall(
        r"^test result: (?:ok|FAILED)\. (\d+) passed; (\d+) failed; (\d+) ignored; "
        r"0 measured; 0 filtered out;", log, re.M)
    # Native code can write directly to stderr midway through a libtest case
    # line. Recover a passing identity only from libtest's explicit successes
    # list, with its case prefix and the summary as independent checks.
    if len(summary) == 1 and int(summary[0][0]) > counts["ok"]:
        lists = re.findall(r"^successes:\n(?:\n)?((?:    \S+\n)+)", log, re.M)
        if len(lists) == 1:
            successes = lists[0].split()
            passed = {name for name, case in cases.items() if case["status"] == "passed"}
            if (len(successes) == len(set(successes)) == int(summary[0][0])
                    and passed <= set(successes)):
                for name in set(successes) - cases.keys():
                    if re.search(rf"(?:^|\s)test {re.escape(name)} \.\.\.", log, re.M):
                        cases[name] = {"status": "passed"}
                        counts["ok"] += 1
    expected = tuple(str(counts[key]) for key in ("ok", "FAILED", "ignored"))
    if summary != [expected] or not cases:
        raise ValueError("incomplete or filtered libtest output")
    # Optional runtime tests return early and print a reason captured by --show-output.
    case = None
    for line in log.splitlines():
        header = re.fullmatch(r"---- (\S+) stdout ----", line)
        if header:
            case = header[1]
        elif line.startswith(("skipping:", "skipped:")):
            if case not in cases:
                raise ValueError("skip without test identity")
            if cases[case]["status"] == "passed":
                cases[case] = {"status": "skipped", "reason": line.split(":", 1)[1].strip()}
    return cases


def collect(events):
    targets = {}
    expected = set()
    errors = []
    for line in events:
        event = json.loads(line)
        if event.get("configured", {}).get("targetKind") == "rust_test rule":
            expected.add(event["id"]["targetConfigured"]["label"])
        if "testResult" not in event:
            continue
        label = event["id"]["testResult"]["label"]
        result = event["testResult"]
        if label in targets:
            errors.append(f"{label}: multiple runs, shards or attempts")
            continue
        target = targets[label] = {"status": result["status"], "cases": {}}
        try:
            if result.get("cachedLocally") or result.get("executionInfo", {}).get("cachedRemotely"):
                raise ValueError("cached result")
            target["utc_date"] = result["testAttemptStart"]
            log, = [f["uri"] for f in result["testActionOutput"] if f["name"] == "test.log"]
            url = urlsplit(log)
            if url.scheme != "file":
                raise ValueError("local test.log required")
            target["cases"] = parse_log(Path(unquote(url.path)).read_text())
        except (KeyError, OSError, ValueError) as error:
            errors.append(f"{label}: {error}")
        if result["status"] != "PASSED" or any(
                case["status"] == "failed" for case in target["cases"].values()):
            errors.append(f"{label}: test failed")
    for label in sorted(expected - targets.keys()):
        errors.append(f"{label}: no test result")
    if not targets:
        errors.append("no Bazel results")
    return targets, errors


# Bazel compiles this assertion together with the generated source.
GENERATED = ("//crates/g0-ir:generated_execution_mlp_test", "generated_execution_mlp_matches_golden_values")
NM_LIB_FFI_TARGETS = (
    "//plugins/nm_lib:nm_lib_session_test",
    "//plugins/nm_lib:nm_lib_ffi_unit_test",
)


def test_owners(root):
    """Resolve rust_test sources, including crate-under-test and generated inputs."""
    xml = subprocess.check_output(["bazel", "query", 'kind("rust_test|rust_library|genrule", //...)',
                                   "--lockfile_mode=error", "--output=xml"], cwd=root)
    rules = {rule.get("name"): rule for rule in ET.fromstring(xml).findall("rule")}
    owners = {}
    for label, rule in rules.items():
        if rule.get("class") != "rust_test":
            continue
        inputs = list(rule.findall("label[@name='crate']")) + rule.findall("list[@name='srcs']/label")
        for item in inputs:
            src = item.get("value")
            if src in rules:
                inputs.extend(rules[src].findall("list[@name='srcs']/label"))
            elif src.startswith("//") and src.endswith(".rs"):
                path = src[2:].replace(":", "/").lstrip("/")
                owners.setdefault(path, set()).add(label)
    return owners


def cargo_inventory(archive):
    """Ask each Cargo-built libtest executable for names only, without running cases."""
    cmd = ["cargo", "test", "--workspace", "--all-targets", "--locked", "--no-run",
           "--message-format=json"]
    env = os.environ.copy()
    if archive:
        cmd += ["--features", "g0-ir-nm_lib/ffi"]
        env["NM_LIB_STATIC_DIR"] = str(archive.absolute().parent)
    output = subprocess.check_output(cmd, cwd=ROOT, env=env, text=True)
    owners = test_owners(ROOT)
    cases = set()
    for line in output.splitlines():
        artifact = json.loads(line)
        if (artifact["reason"] != "compiler-artifact" or not artifact["profile"]["test"]
                or not artifact["executable"]):
            continue
        listing = subprocess.check_output([artifact["executable"], "--list"], text=True)
        names = re.findall(r"^(.+): test$", listing, re.M)
        if not names:
            continue
        src = Path(artifact["target"]["src_path"]).relative_to(ROOT).as_posix()
        labels = owners.get(src, set())
        if len(labels) != 1:
            raise ValueError(f"{src}: expected one Bazel test owner, got {labels}")
        label, = labels
        for test in names:
            if (label, test) in cases:
                raise ValueError(f"duplicate Cargo test {label} {test}")
            cases.add((label, test))
    return cases


def compare_inventory(targets, cargo):
    actual = {(label, name) for label, target in targets.items() for name in target["cases"]}
    expected = cargo | {GENERATED}
    return ([f"missing from Bazel: {label} {test}" for label, test in sorted(expected - actual)]
            + [f"only in Bazel: {label} {test}" for label, test in sorted(actual - expected)])


def run(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--local-backends", action="store_true",
                        help="require local Core AI, PyTorch and TensorFlow environments")
    parser.add_argument("--nm-lib-archive", type=Path, help="also test the nm_lib C API with this static archive")
    parser.add_argument("--check-cargo", action="store_true",
                        help="cross-check test identities against Cargo discovery")
    args = parser.parse_args(argv)
    if args.nm_lib_archive and args.nm_lib_archive.name != "libnm_api_static.a":
        parser.error("--nm-lib-archive must name libnm_api_static.a")
    REPORT.parent.mkdir(exist_ok=True)
    REPORT.unlink(missing_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        events = Path(tmp) / "events.jsonl"
        cmd = ["bazel", "test", "//...", "--lockfile_mode=error", "--keep_going",
               "--runs_per_test=1", "--flaky_test_attempts=1",
               "--nocache_test_results", "--test_arg=--show-output", "--test_arg=--color=never",
               f"--build_event_json_file={events}"]
        if args.local_backends:
            cmd += [f"--test_env=G0_IR_BACKEND_ROOT={ROOT}", "--test_env=G0_IR_REQUIRE_BACKENDS=1"]
            if "NM_LIB_DIR" in os.environ:
                cmd.append("--test_env=NM_LIB_DIR")
        if args.nm_lib_archive:
            repo = Path(tmp) / "nm_lib_archive"
            repo.mkdir()
            (repo / "REPO.bazel").touch()
            (repo / "BUILD.bazel").write_text('exports_files(["libnm_api_static.a"])\n')
            (repo / "libnm_api_static.a").symlink_to(args.nm_lib_archive.resolve(strict=True))
            cmd += [f"--inject_repository=nm_lib_archive={repo}", *NM_LIB_FFI_TARGETS]
        status = subprocess.run(cmd, cwd=ROOT).returncode
        with events.open() as stream:
            targets, errors = collect(stream)
    counts = Counter(case["status"] for target in targets.values() for case in target["cases"].values())
    if status:
        errors.append(f"Bazel exited with {status}")
    revision = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True)
    report = dict(revision=revision.stdout.strip() or None, platform=platform.system(),
                  local_backends=args.local_backends, nm_lib_ffi=bool(args.nm_lib_archive),
                  arch=platform.machine(), targets=targets, counts=counts, errors=errors)
    if args.check_cargo:
        try:
            cargo = cargo_inventory(args.nm_lib_archive)
            report["cargo_cases"] = len(cargo)
            errors.extend(compare_inventory(targets, cargo))
        except (OSError, ValueError, ET.ParseError, subprocess.CalledProcessError) as error:
            errors.append(f"Cargo inventory failed: {error}")
    REPORT.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")
    print(f"{REPORT}: {len(targets)} targets, {dict(counts)}")
    for error in errors:
        print(error, file=sys.stderr)
    return report


if __name__ == "__main__":
    enter_checkout()
    sys.exit(int(bool(run()["errors"])))
