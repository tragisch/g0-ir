"""Render saved G0-IR evidence as Markdown, without running any tests."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
import re
import subprocess
import tempfile

from tools.testing.native_tests import enter_checkout
from tools.mantra.pilot import ROOT, DOCS, MATRIX, catalog, matrix, record_link, verdict
from tools.release.release import CRATES, candidate_files

# These cases execute the corpus. Profile and generation checks alone do not.
CORPUS = {
    "Reference": ("//crates/g0-ir:conformance_corpus_test", "conformance_helper_reads_the_corpus_and_the_reference_meets_it"),
    "Rust": ("//crates/g0-ir:conformance_corpus_test", "generated_rust_runs_every_accepted_case"),
    "Core AI": ("//plugins/coreai:coreai_opset2_e2e_test", "accepted_corpus_runs_in_core_ai"),
    "PyTorch": ("//plugins/pytorch:pytorch_backend_test", "conformance_corpus_runs_in_pytorch"),
    "TensorFlow": ("//plugins/tensorflow:tensorflow_backend_test", "corpus_matches_rust_and_manifest"),
    "nm_lib": ("//plugins/nm_lib:nm_lib_session_test", "supported_corpus_runs_through_ffi"),
}


def check_manifest(directory, host):
    manifest = json.loads((directory / "evidence.json").read_text())
    required = {"coverage.json", "annotations.json", "test-runs.json", "native-tests.json",
                "traceability.md", "impact.md", "changes.diff", "report/index.html"}
    actual = candidate_files(directory)
    expected = manifest["files"]
    sealed = {name for name in actual if name.startswith(("report/", "candidate/"))} | required
    if manifest["revision"] != host["revision"] or expected.keys() != sealed or any(
            actual.get(name) != digest for name, digest in expected.items()):
        raise ValueError(f"{directory}: incomplete or altered evidence manifest")


def read_run(directory, *, require_manifest=False):
    path, = [directory / name for name in ("coverage.json", "platform.json") if (directory / name).is_file()]
    host = json.loads(path.read_text())
    data = (directory / "test-runs.json").read_bytes()
    if host["dirty"] or not host["revision"] or hashlib.sha256(data).hexdigest() != host["test_sha256"]:
        raise ValueError(f"{directory}: need a clean revision and matching test results")
    if require_manifest or (directory / "evidence.json").exists():
        check_manifest(directory, host)
    cases = {}
    links = set()
    for run in json.loads(data)["test_runs"]:
        for case in run["test_cases"]:
            key = run["name"], case["name"]
            if key in cases or case["state"] not in ("passed", "failed", "skipped"):
                raise ValueError(f"{directory}: invalid test result {key}")
            cases[key] = case["state"]
            for req in case.get("verified_reqs", []):
                links.add((req, *key, "verifies"))
            for req in case.get("properties", {}).get("Supplementary requirements", []):
                links.add((req, *key, "clarifies"))
            if key == ("release", "packaged_consumer"):
                manifest = case.get("properties", {}).get("Candidate SHA-256")
                if manifest:
                    if manifest != candidate_files(directory / "candidate"):
                        raise ValueError(f"{directory}: candidate checksum mismatch")
                    host["candidate"] = manifest
    if "requirements" in host:
        expected = {(req, t["label"], t["name"], t["kind"])
                    for req, row in host["requirements"].items() for t in row["tests"]}
        if links != expected:
            raise ValueError(f"{directory}: raw test links differ from coverage")
    return host, cases


def platforms(runs):
    revisions = {host["revision"] for host, _ in runs}
    if len(revisions) != 1:
        raise ValueError("use evidence from one revision")
    lines = ["## Platforms and execution", "", f"Commit `{revisions.pop()}` applies to every run.", "",
             "| Run | Platform | Environment | Bazel | rustc | Cargo | Evidence |",
             "| --- | --- | --- | --- | --- | --- | --- |"]
    for i, (host, _) in enumerate(runs, 1):
        env = " ".join(host["environment"].split()).replace("|", r"\|")
        kind = "Mantra" if "requirements" in host else "Tests only"
        versions = "{bazel} | {rustc} | {cargo}".format(**host["versions"])
        lines.append(f"| R{i} | {host['platform']} {host['arch']} | {env} | {versions} | {kind} |")
    for i, (host, _) in enumerate(runs, 1):
        if "runtime" in host:
            lines.extend(["", f"### R{i} runtime metadata", "", "```json",
                          json.dumps(host["runtime"], indent=2, sort_keys=True), "```"])
    lines.extend(["", "Each corpus column shows one execution test. Totals include all reported cases, "
                  "including skipped optional suites. Runs overlap and must be read separately.", "",
                  "| Run | Passed | Failed | Skipped | " + " | ".join(CORPUS) + " |",
                  "| --- | ---: | ---: | ---: |" + " --- |" * len(CORPUS)])
    for i, (_, cases) in enumerate(runs, 1):
        counts = Counter(cases.values())
        states = " | ".join(cases[key] for key in CORPUS.values())
        lines.append(f"| R{i} | {counts['passed']} | {counts['failed']} | {counts['skipped']} | {states} |")
    lines.extend(["", "Consumer checks run on Rust 1.85.0 and 1.99.1.", "",
                  "| Run | Toolchains | Inventory | Packaged consumer | Published consumer |",
                  "| --- | --- | --- | --- | --- |"])
    for i, (_, cases) in enumerate(runs, 1):
        checks = ("toolchains", "inventory", "packaged_consumer", "published_consumer")
        lines.append(f"| R{i} | " + " | ".join(cases["release", name] for name in checks) + " |")
    return lines


def release(runs):
    lines = ["# G0-IR release evidence", "", *platforms(runs), "", "## Requirement results", ""]
    verified = {f"R{i}": host for i, (host, _) in enumerate(runs, 1) if "requirements" in host}
    if not verified:
        raise ValueError("release evidence needs at least one Mantra run")
    first = next(iter(verified.values()))
    rows, refs = first["requirements"], first["references"]
    goals = sorted({row["parent"] for row in rows.values()})
    designs = {row["design"] for row in rows.values()}
    lines.append(f"{len(goals)} product goals · {len(rows)} active requirements · {len(designs)} designs")
    lines.append("")
    for i, (host, cases) in enumerate(runs, 1):
        if "requirements" not in host:
            continue
        current = host["requirements"]
        counts = Counter(row["state"] for row in current.values())
        if not rows or rows.keys() != current.keys() or refs != host["references"] or counts != host["counts"]:
            raise ValueError(f"R{i}: inconsistent Mantra catalog or totals")
        for key, row in current.items():
            if row["state"] != verdict(row) or any(
                    cases[t["label"], t["name"]] != ("skipped" if t["status"] == "ignored" else t["status"])
                    for t in row["tests"]):
                raise ValueError(f"R{i}: inconsistent evidence for {key}")
        lines.append(f"- **R{i}** " + ", ".join(f"{n} {state}" for state, n in sorted(counts.items())))

    lines.extend(["", "Verified requirements by goal. Each denominator includes skips.", "",
                  "| Product goal | " + " | ".join(verified) + " |",
                  "| --- |" + " ---: |" * len(verified)])
    for goal in goals:
        keys = [key for key, row in rows.items() if row["parent"] == goal]
        totals = [sum(host["requirements"][key]["state"] == "verified" for key in keys)
                  for host in verified.values()]
        lines.append(f"| {goal} {refs[goal]['title']} | " + " | ".join(f"{n}/{len(keys)}" for n in totals) + " |")
    lines.extend(["", "## Limits and open decisions", "",
                  "Only passing acceptance tests verify a requirement. A tests-only run supplies "
                  "platform evidence without a Mantra verdict. Results apply to the listed environments "
                  "and fixtures. See the [design review](../../docs/verification/review.md) for boundaries.",
                  "", "Review all failures and decide which skipped environments the release must support. "
                  "Publication requires a separate decision.", ""])
    for i, (_, cases) in enumerate(runs, 1):
        for (suite, name), state in cases.items():
            if state == "failed":
                lines.append(f"- R{i} failed `{suite}` · `{name}`")
    for system, arch in (("Darwin", "arm64"), ("Linux", "x86_64")):
        if not any((host["platform"], host["arch"]) == (system, arch) and
                   all(cases["release", name] == "passed" for name in ("toolchains", "inventory", "packaged_consumer"))
                   for host, cases in runs):
            lines.append(f"- Missing complete toolchain, inventory and packaged consumer evidence on {system} {arch}.")
    if not any(cases["release", "published_consumer"] == "passed" for _, cases in runs):
        lines.append("- REQ-REL-006 remains open. Check public resolution after publication.")
    for key, row in sorted(rows.items()):
        if row["gap"]:
            lines.append(f"- {key} {row['gap']}")

    lines.extend(["", "## Evidence by product goal", "",
                  "Follow the IDs for acceptance criteria and designs. Tests link to their declarations. "
                  "The [standard matrix](../../docs/verification/traceability.md) also lists implementation "
                  "sites and supplementary checks.", ""])
    for goal in goals:
        lines.extend([f"### {record_link(goal, refs[goal])} {refs[goal]['title']}", "",
                      "| Requirement | Design | Acceptance tests | " + " | ".join(verified) + " |",
                      "| --- | --- | --- |" + " --- |" * len(verified)])
        for key, row in sorted(rows.items()):
            if row["parent"] != goal:
                continue
            design = row["design"]
            links = "<br>".join(f"[`{t['name']}`](../../{t['filepath']}#L{t['line']})"
                                for t in row["tests"] if t["kind"] == "verifies")
            states = " | ".join(host["requirements"][key]["state"] for host in verified.values())
            lines.append(f"| {record_link(key, row)} {row['title']} | "
                         f"{record_link(design, refs[design])} {refs[design]['title']} | {links or '—'} | {states} |")
        lines.append("")
    return lines


def check_catalog(host):
    """Compare with the contracts and traceability matrix at the tested commit."""
    revision = host["revision"]
    if not re.fullmatch(r"[0-9a-f]{40}", revision):
        raise ValueError("candidate needs a full Git revision")
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True)
    with tempfile.TemporaryDirectory() as tmp:
        root = Path(tmp)
        for path in git("ls-tree", "-r", "--name-only", revision, "--", *DOCS).splitlines():
            if path.endswith(".md"):
                target = root / path
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_text(git("show", f"{revision}:{path}"))
        records = catalog(root)
    active = {key: row for key, row in records.items() if not row.get("deprecated")}
    expected = {key: row for key, row in active.items() if key.startswith("REQ-")}
    rows = host["requirements"]
    if expected.keys() != rows.keys() or host["references"] != {
            key: row for key, row in active.items() if key not in expected}:
        raise ValueError("candidate catalog differs from Git")
    for key, row in expected.items():
        if any(rows[key][field] != value for field, value in row.items()
               if field not in ("implementations", "tests")):
            raise ValueError(f"{key}: contract differs from Git")
    def trace_rows(text):
        return [re.sub(r" · (passed|failed|skipped|ignored)(?=<br>| \|)|\*\*(verified|failed|skipped|partial|uncovered)\*\*", "", line)
                for line in text.splitlines() if line.startswith("| [REQ-")]
    if trace_rows(matrix(records, rows)) != trace_rows(git("show", f"{revision}:{MATRIX}")):
        raise ValueError("candidate traces differ from Git matrix")


# Runtime-only contracts require an equipped host. All other contracts are
# mandatory on each supported platform. Core AI requires macOS.
OPTIONAL_RUNTIME = {
    "REQ-COREAI-004",
    "REQ-NMLIB-003", "REQ-NMLIB-004", "REQ-NMLIB-005", "REQ-NMLIB-006",
    *(f"REQ-TF-{n:03}" for n in range(2, 11)),
    *(f"REQ-TORCH-{n:03}" for n in range(2, 9)),
    *(f"REQ-XFW-{n:03}" for n in range(1, 4)),
}
PUBLIC = "REQ-REL-006"


def release_requirements(rows):
    return {key for key, row in rows.items() if row.get("planned") is not True}


def check_platform_scope(runs, required):
    scope = release_requirements(runs[0][0]["requirements"])
    for platform in sorted(required):
        verified = {key for host, _ in runs
                    if (host["platform"], host["arch"]) == platform
                    for key, row in host["requirements"].items() if row["state"] == "verified"}
        missing = scope - OPTIONAL_RUNTIME - {PUBLIC} - verified
        if platform == ("Darwin", "arm64") and "REQ-COREAI-004" in scope:
            missing |= {"REQ-COREAI-004"} - verified
        if missing:
            raise ValueError(f"{platform}: missing mandatory acceptance evidence: {sorted(missing)}")


def candidate(runs):
    for host, _ in runs:
        check_catalog(host)
    lines = release(runs)
    required = {("Darwin", "arm64"), ("Linux", "x86_64")}
    files = runs[0][0].get("candidate")
    if not files or len([p for p in files if p.endswith(".crate")]) != len(CRATES):
        raise ValueError("missing candidate archives")
    platforms_required = required.copy()
    covered = set()
    for host, cases in runs:
        if host.get("candidate") != files:
            raise ValueError("different candidate files")
        if ("requirements" not in host or "failed" in cases.values() or
                any(cases["release", name] != "passed" for name in ("toolchains", "inventory", "packaged_consumer"))):
            raise ValueError("need successful Mantra and staged consumer runs")
        required.discard((host["platform"], host["arch"]))
        covered.update(key for key, row in host["requirements"].items() if row["state"] == "verified")
    if required:
        raise ValueError(f"missing candidate platform: {required}")
    check_platform_scope(runs, platforms_required)
    rows = runs[0][0]["requirements"]
    scope = release_requirements(rows)
    missing = scope - covered - {PUBLIC}
    if missing:
        raise ValueError(f"missing acceptance evidence: {sorted(missing)}")
    lines[2:2] = [
        f"The release scope contains {len(scope)} requirements. "
        f"The report retains {len(rows) - len(scope)} explicitly planned requirements outside that scope.",
        "", "## Identical candidate files", "", "SHA-256 checksums", "", "```text",
        *(f"{digest}  {path}" for path, digest in sorted(files.items())), "```", ""]
    return lines


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--release", action="store_true", help="include Mantra results by goal and requirement")
    mode.add_argument("--candidate", action="store_true", help="require identical packages and both release hosts")
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    runs = [read_run(directory, require_manifest=args.candidate) for directory in args.directories]
    render = candidate if args.candidate else release if args.release else platforms
    print("\n".join(render(runs)))


if __name__ == "__main__":
    enter_checkout()
    try:
        main()
    except (OSError, KeyError, ValueError) as error:
        sys.exit(f"Report: {error}")
