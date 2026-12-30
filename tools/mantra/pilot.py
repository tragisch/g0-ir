"""Collect G0-IR requirements with Mantra and fresh native Bazel results."""
from collections import Counter, defaultdict
from datetime import datetime, timezone
from difflib import unified_diff
import hashlib
import json
import os
import platform
from pathlib import Path
import re
import shutil
import sqlite3
import subprocess
import sys
import tempfile
import xml.etree.ElementTree as ET

from tools.release import release
from tools.mantra import burn, coreai_native, cubecl
from tools.testing.native_tests import NM_LIB_FFI_TARGETS, ROOT, enter_checkout, run as run_tests, test_owners

OUTPUT = ROOT / "target/mantra"
MATRIX = "docs/verification/traceability.md"
CLI = "//tools/third_party/mantra:mantra"
DOCS = ("docs/requirements", "docs/architecture")
HEADING = re.compile(r"^# `(PRD-\d{3}|(?:REQ|DES)-[A-Z]+-\d{3})`: (.+)$", re.M)
MARKER = re.compile(r"// (links|satisfies|verifies|clarifies): (\S+)")
METHODS = {"Unit", "Integration", "Reference", "Differential", "Golden", "Conformance"}


def catalog(root):
    records = {}
    for directory in DOCS:
        for path in sorted((root / directory).glob("*.md")):
            text = path.read_text()
            headings = list(HEADING.finditer(text))
            for i, match in enumerate(headings):
                key, title = match.groups()
                if key in records:
                    raise ValueError(f"duplicate ID {key}")
                row = records[key] = dict(title=title, path=path.relative_to(root).as_posix(),
                                          line=text.count("\n", 0, match.start()) + 1)
                end = headings[i + 1].start() if i + 1 < len(headings) else len(text)
                body = text[match.end():end]
                fields = dict(re.findall(r"^- \*\*(\w+):\*\* (.+)$", body, re.M))
                if "Deprecated" in fields or "Replaces" in fields:
                    row.update(deprecated=fields.get("Deprecated") == "true",
                               replaces=json.loads(fields.get("Replaces", "[]")))
                if fields.get("Consolidated") == "true":
                    if not row.get("deprecated"):
                        raise ValueError(f"{key}: consolidation marker requires retirement")
                    row["consolidated"] = True
                if key.startswith("REQ-"):
                    parent, = json.loads(fields["Parents"])
                    acceptance = re.findall(r"^\*\*Acceptance\.\*\* (.+)$", body, re.M)
                    if not acceptance or not json.loads(fields.get("Source", '""')) or "Design" not in fields:
                        raise ValueError(f"{key}: missing acceptance, source or design")
                    gap = re.search(r"^\*\*Open\.\*\* (.+)$", body, re.M)
                    method = json.loads(fields.get("Method", '""'))
                    backend = json.loads(fields.get("Backend", '"Core"'))
                    if method not in METHODS or not isinstance(backend, str) or not backend.strip():
                        raise ValueError(f"{key}: invalid verification method or backend")
                    row.update(parent=parent, design=json.loads(fields["Design"]), source=json.loads(fields["Source"]),
                               method=method, backend=backend,
                               deprecated=fields.get("Deprecated") == "true",
                               replaces=json.loads(fields.get("Replaces", "[]")),
                               planned=fields.get("Planned") == "true",
                               acceptance="\n".join(acceptance), gap=gap[1] if gap else "",
                               implementations=[], tests=[])
    for key, row in records.items():
        if key.startswith("REQ-"):
            for field, prefix in (("parent", "PRD-"), ("design", "DES-")):
                ref = row[field]
                if ref not in records or not ref.startswith(prefix):
                    raise ValueError(f"{key}: invalid {field} {ref}")
                if not row.get("deprecated") and records[ref].get("deprecated"):
                    raise ValueError(f"{key}: {field} {ref} is retired")
    retired = Counter(k for k, row in records.items() if row.get("deprecated"))
    replacements = Counter(old for row in records.values() if not row.get("deprecated")
                           for old in row.get("replaces", []))
    if retired != replacements:
        raise ValueError("each deprecated requirement needs one active successor")
    for row_key, row in records.items():
        if any(old.split("-")[0] != row_key.split("-")[0] for old in row.get("replaces", [])):
            raise ValueError(f"{row_key}: replacement changes record kind")
    return records


def successors(records):
    return {old: key for key, row in records.items() if not row.get("deprecated")
            for old in row.get("replaces", [])}


def consolidated_successors(records):
    return {old: key for old, key in successors(records).items() if records[old].get("consolidated")}


def external_annotations(root, records, owners, files, tests):
    """Resolve unique declaration prefixes in sources without inline markers."""
    manifest = root / "tools/mantra/bindings.json"
    if not manifest.exists():
        return
    for path, bindings in json.loads(manifest.read_text()).items():
        data = (root / path).read_bytes()
        info = dict(filepath=path, file_hash=hashlib.sha256(data).hexdigest())
        content = data.decode()
        lines = content.splitlines()
        traces = []
        for prefix, keys in bindings.items():
            kind = "verifies"
            if isinstance(keys, dict):
                if set(keys) != {"clarifies"} or not ((path.endswith(".py") and prefix.startswith("    def test_"))
                                                       or (path in ("tools/mantra/coreai_native.py", "tools/mantra/burn.py") and prefix.startswith("def "))):
                    raise ValueError(f"{path}: invalid supplementary binding {prefix}")
                kind, keys = "clarifies", keys["clarifies"]
            if not isinstance(keys, list) or not keys:
                raise ValueError(f"{path}: empty or invalid binding {prefix}")
            matches = [i for i, line in enumerate(lines) if line.startswith(prefix)]
            if len(matches) != 1 or any(k not in records or not k.startswith("REQ-") for k in keys):
                raise ValueError(f"{path}: check binding {prefix}")
            i = matches[0]
            location = dict(**info, line=i + 1)
            if path.endswith(".py") and prefix.startswith("    def test_"):
                name = re.fullmatch(r"    def (test_\w+)\(self\):", lines[i])
                if not name or not Path(path).name.startswith("test_"):
                    raise ValueError(f"{path}: check Python test binding {prefix}")
                tests["python:" + path, name[1]] = (dict.fromkeys(keys, kind), location)
                traces.append(dict(kind=kind, ids=keys, line=i + 1))
            elif path in ("tools/release/release.py", "tools/mantra/burn.py", "tools/mantra/cubecl.py", "tools/mantra/coreai_native.py") and prefix.startswith("def "):
                name = prefix.removeprefix("def ").removesuffix("(")
                label = {"tools/mantra/burn.py": burn.LABEL, "tools/mantra/cubecl.py": cubecl.LABEL, "tools/mantra/coreai_native.py": coreai_native.LABEL}.get(path, "release")
                tests[label, name] = (dict.fromkeys(keys, kind), location)
                traces.append(dict(kind=kind, ids=keys, line=i + 1))
            elif prefix.startswith(("fn ", "    fn ")) and ("tests" in Path(path).parts or prefix.startswith("    ")):
                function = re.fullmatch(r"fn (\w+)\(\) \{", lines[i].strip())
                if not function or not i or lines[i - 1].strip() != "#[test]" or len(owners.get(path, ())) != 1:
                    raise ValueError(f"{path}: check test binding {prefix}")
                module = "tests::" if prefix.startswith("    ") else ""
                identity = (next(iter(owners[path])), module + function[1])
                if identity in tests:
                    raise ValueError(f"duplicate test {identity}")
                tests[identity] = (dict.fromkeys(keys, "verifies"), location)
                traces.append(dict(kind="verifies", ids=keys, line=i + 1))
            else:
                name = prefix.split("(")[0].split()[-1]
                for key in keys:
                    records[key]["implementations"].append(dict(**location, name=name))
                traces.append(dict(kind="satisfies", ids=keys, line=i + 1))
        existing = next((f for f in files if f["filepath"] == path), None)
        if existing:
            existing["annotations"]["traces"].extend(traces)
        else:
            files.append(dict(**info, content=content, annotations=dict(traces=traces)))


def annotations(root, records):
    files, tests = [], {}
    owners = test_owners(root)
    owners.update(cubecl.OWNERS)
    owners.update(burn.OWNERS)
    aliases = consolidated_successors(records)
    for package in [root, *sorted(root.glob("crates/*")), *sorted(root.glob("plugins/*"))]:
        for path in sorted(p for sub in ("src", "tests") for p in (package / sub).rglob("*.rs")):
            data = path.read_bytes()
            info = dict(filepath=path.relative_to(root).as_posix(),
                        file_hash=hashlib.sha256(data).hexdigest())
            content = data.decode()
            lines = content.splitlines()
            traces, pending = [], {}
            module = ""
            for line, raw in enumerate(lines, 1):
                text = raw.strip()
                marker = MARKER.fullmatch(text)
                if marker:
                    kind, key = marker.groups()
                    prefix = "DES-" if kind == "links" else "REQ-"
                    if key not in records or not key.startswith(prefix) or key in pending:
                        raise ValueError(f"{path}:{line}: unknown or duplicate {key}")
                    pending[key] = kind
                    traces.append(dict(kind=kind, ids=[key], line=line))
                    continue
                prefix = re.fullmatch(r"// libtest-module: (\w+(?:::\w+)*)", text)
                if prefix and pending and not module:
                    module = prefix[1] + "::"
                    continue
                if re.match(r"//\s*(links|satisfies|verifies|clarifies|libtest-module)\b", text):
                    raise ValueError(f"{path}:{line}: malformed marker")
                if not pending:
                    continue
                location = dict(**info, line=line)
                if text == "#[test]":
                    function = re.match(r"fn (\w+)\(", lines[line].strip() if line < len(lines) else "")
                    labels = owners.get(info["filepath"], set())
                    if (not function or len(labels) != 1 or (raw != text and not module)
                            or set(pending.values()) - {"verifies", "clarifies"}):
                        raise ValueError(f"{path}:{line}: check test name, module and owners {labels}")
                    identity = (next(iter(labels)), module + function[1])
                    if identity in tests:
                        raise ValueError(f"duplicate test {identity}")
                    location["line"] += 1
                    tests[identity] = (pending, location)
                    module = ""
                else:
                    function = re.match(r"(?:pub(?:\(\w+\))? )?(?:fn|const|struct|enum|trait|type|static) (\w+)", text)
                    claims = [key for key, kind in pending.items() if kind == "satisfies"]
                    designs = {key for key, kind in pending.items() if kind == "links"}
                    if (module or not path.is_relative_to(package / "src") or not function
                            or not claims or len(claims) + len(designs) != len(pending)
                            or {aliases.get(key, key) for key in designs}
                            != {aliases.get(records[key]["design"], records[key]["design"]) for key in claims}):
                        raise ValueError(f"{path}:{line}: check declaration and design links")
                    for key in claims:
                        records[key]["implementations"].append(dict(**location, name=function[1]))
                pending = {}
            if pending:
                raise ValueError(f"{path}: dangling marker")
            if traces:
                files.append(dict(**info, content=content, annotations=dict(traces=traces)))
    external_annotations(root, records, owners, files, tests)
    # Keep direct traces to the historical criterion as well as its active
    # successor. Test verdicts are aggregated at the active contract below.
    for file in files:
        for trace in file["annotations"]["traces"]:
            original = trace["ids"]
            if any(records[key].get("deprecated") and key not in aliases for key in original):
                raise ValueError(f"{file['filepath']}:{trace['line']}: trace to a retired contract")
            trace["ids"] = list(dict.fromkeys([*original, *(aliases.get(key, key) for key in original)]))
    for old, key in aliases.items():
        if old.startswith("REQ-"):
            for link in records[old]["implementations"]:
                if link not in records[key]["implementations"]:
                    records[key]["implementations"].append(link)
    if not tests:
        raise ValueError("no annotated tests")
    return {"files": files}, tests


def validate_run(report):
    targets = report["targets"]
    failed = {f"{label}: test failed" for label, target in targets.items()
              if target["status"] == "FAILED"
              and any(c["status"] == "failed" for c in target["cases"].values())}
    if failed:
        failed.add("Bazel exited with 3")
    if not targets or set(report["errors"]) != failed:
        raise ValueError(f"inconsistent Bazel results: {report['errors']}")


def evidence(records, tests, targets, *, nm_lib_ffi=True):
    aliases = consolidated_successors(records)
    # These manual targets are absent from //... without the external archive.
    if not nm_lib_ffi:
        for ffi in NM_LIB_FFI_TARGETS:
            if ffi not in targets:
                skipped = {name: dict(status="skipped", reason="No nm_lib archive requested")
                           for label, name in tests if label == ffi}
                if skipped:
                    targets = {**targets, ffi: dict(utc_date=next(iter(targets.values()))["utc_date"], cases=skipped)}
    runs = []
    missing = set(tests)
    for label, target in sorted(targets.items()):
        cases = []
        for name, result in sorted(target["cases"].items()):
            state = result["status"]
            if state not in ("passed", "failed", "ignored", "skipped"):
                raise ValueError(f"unknown result for {label} {name}")
            case = dict(name=name, state="skipped" if state == "ignored" else state, verified_reqs=[])
            if "reason" in result:
                case["state_properties"] = {"Reason": result["reason"]}
            if (label, name) in tests:
                missing.remove((label, name))
                markers, location = tests[label, name]
                case["location"] = location
                related = []
                resolved = {}
                for key, kind in markers.items():
                    active_key = aliases.get(key, key)
                    if resolved.get(active_key) != "verifies":
                        resolved[active_key] = kind
                for key, kind in resolved.items():
                    row = records[key]
                    if kind == "verifies" and row["gap"]:
                        raise ValueError(f"{key}: acceptance claim with an open gap")
                    (case["verified_reqs"] if kind == "verifies" else related).append(key)
                    row["tests"].append(dict(**location, label=label, name=name, kind=kind, **result))
                case["properties"] = {"Supplementary requirements": related}
                if any(key in aliases or records[key].get("replaces") for key in markers):
                    case["properties"]["Criterion roles"] = [f"{kind} {key}" for key, kind in markers.items()]
                if "candidate" in result:
                    case["properties"]["Candidate SHA-256"] = result["candidate"]
            cases.append(case)
        runs.append(dict(name=label, utc_date=target["utc_date"], nr_of_test_cases=len(cases),
                         test_cases=cases))
    if missing:
        raise ValueError(f"missing annotated results: {sorted(missing)}")
    return {"test_runs": runs}


def classify_native(runs):
    technical = {("//crates/g0-ir:conformance_corpus_test", "ulp_distance_counts_representable_steps"):
                 "Checks the test helper that compares regenerated fixtures."}
    counts = Counter()
    for run in runs["test_runs"]:
        if not run["name"].startswith("//"):
            continue
        for case in run["test_cases"]:
            identity = run["name"], case["name"]
            properties = case.setdefault("properties", {})
            if case["verified_reqs"]:
                role = "acceptance"
            elif properties.get("Supplementary requirements"):
                role = "supplementary"
            elif identity in technical:
                role = "technical"
                properties["Reason"] = technical.pop(identity)
            else:
                raise ValueError(f"unclassified native test: {identity}")
            properties["Test role"] = role
            counts[role] += 1
    if technical:
        raise ValueError(f"stale technical tests: {sorted(technical)}")
    return counts


def verdict(row):
    states = {t["status"] for t in row["tests"] if t["kind"] == "verifies"}
    if row["planned"]:
        if not row["gap"] or row["implementations"] or states:
            raise ValueError(f"invalid planned claim for {row['title']}")
        return "uncovered"
    if not row["implementations"]:
        raise ValueError(f"missing implementation for {row['title']}")
    if "failed" in states:
        return "failed"
    if states & {"skipped", "ignored"}:
        return "skipped"
    if states == {"passed"}:
        return "verified"
    if not row["gap"]:
        raise ValueError(f"undocumented test gap for {row['title']}")
    return "partial" if row["tests"] else "uncovered"


def check_import(db, records, files, runs, rows):
    def check(table, columns, expected):
        actual = set(db.execute(f"SELECT {columns} FROM {table}"))
        if actual != expected:
            raise ValueError(f"Mantra {table} mismatch: {actual ^ expected}")

    check("Requirements", "id", {(key,) for key in records})
    check("DeprecatedRequirements", "id", {(k,) for k, row in records.items() if row.get("deprecated")})
    check("RequirementReplacements", "req_id, replaced_req_id",
          {(key, old) for old, key in successors(records).items()})
    check("RequirementHierarchies", "child_req_id, parent_req_id",
          {(key, row["parent"]) for key, row in records.items() if key.startswith("REQ-")})
    check("UsableNonManualRequirements", "id",
          {(key,) for key, row in records.items() if key in rows or
           (key.startswith("PRD-") and not row.get("deprecated"))})
    check("DirectProductReqTraces", "req_id, filepath, file_hash, line",
           {(key, file["filepath"], file["file_hash"], trace["line"])
           for file in files["files"] for trace in file["annotations"]["traces"] for key in trace["ids"]})
    check("TestCases", "test_run_name, name",
          {(run["name"], case["name"]) for run in runs["test_runs"] for case in run["test_cases"]})
    check("TestCaseVerifiedRequirements", "test_run_name, test_case_name, req_id",
          {(t["label"], t["name"], key) for key, row in rows.items()
           for t in row["tests"] if t["kind"] == "verifies"})
    for state, table in (("verified", "VerifiedRequirements"), ("failed", "FailedRequirements"),
                         ("skipped", "SkippedRequirements")):
        actual = {key for key, in db.execute(f"SELECT id FROM {table}") if key in rows}
        expected = {key for key, row in rows.items() if row["state"] == state}
        if actual != expected:
            raise ValueError(f"Mantra {state} mismatch: {actual ^ expected}")


def record_link(key, row):
    anchor = re.sub(r"[^a-z0-9 -]", "", f"{key} {row['title']}".lower()).replace(" ", "-")
    return f"[{key}](../../{row['path']}#{anchor})"


def matrix(records, rows):
    def record(key):
        return record_link(key, records[key])

    def link(item):
        return f"[`{item['name']}`](../../{item['filepath']}#L{item['line']})"

    counts = Counter(row["state"] for row in rows.values())
    lines = ["# G0-IR requirements evidence", "",
             "Generated by `python3 -m tools.mantra.pilot`. "
             "See the [evidence rules](../../docs/requirements/README.md).", "",
             f"{len(rows)} requirements · " + " · ".join(f"{n} {k}" for k, n in sorted(counts.items())), ""]
    titles = {"STA": "Recurrent state", "MEM": "Static memory", "NUM": "Numerics",
              "RUST": "Generated Rust", "NMLIB": "nm_lib"}
    for domain in sorted({key.split("-")[1] for key in rows}):
        title = titles.get(domain, domain)
        lines.extend([f"## {title}", "", "| Requirement and goal | Design and implementation | Method · backend | Tests | Result |",
                      "| --- | --- | --- | --- | --- |"])
        for key, row in sorted(rows.items()):
            if key.split("-")[1] != domain:
                continue
            claim = f"{record(key)} {row['title']}<br>{record(row['parent'])}"
            for old in row["replaces"]:
                claim += f"<br>Replaces {record(old)}"
            design = "<br>".join([record(row["design"]), *map(link, row["implementations"])])
            tests = "<br>".join(f"{t['kind']} · `{t['label']}` · {link(t)} · {t['status']}" for t in row["tests"])
            lines.append(f"| {claim} | {design} | {row['method']} · {row['backend']} | {tests or '—'} | **{row['state']}** |")
        lines.append("")
    lines.extend(["## Open evidence", ""])
    if counts["verified"] == len(rows):
        lines.append("All listed requirements have passing acceptance tests.")
    for key, row in sorted(rows.items()):
        if row["state"] != "verified":
            detail = (row["gap"] or row["acceptance"]).replace("\n", "<br>")
            lines.append(f"- {record(key)} {detail}")
    return "\n".join(lines) + "\n"


def write_json(name, data):
    (OUTPUT / name).write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")


# Previous matrices identify a test by both target and function.
MOVED_TESTS = {
    ("//crates/vex-format:vex_format_test", "tests::v2_header_points_past_the_complete_layout"): "//crates/g0-ir:vex_format_contract_test",
    ("//crates/vex-format:vex_format_test", "tests::layout_matches_the_native_vex_writer"): "//crates/g0-ir:vex_format_contract_test",
    ("//crates/vex-format:vex_format_test", "tests::rejects_invalid_text_endpoints_and_geometry"): "//crates/g0-ir:vex_format_contract_test",
    ("//:simple_graphs_test", "vex_export_preserves_parallel_inputs_and_escapes_dot"): "//crates/g0-ir:visualization_test",
    ("//:simple_graphs_test", "vex_cli_writes_binary_only_after_validation"): "//crates/g0-ir:visualization_test",
    ("//:external_weights_backends_test", "visualization_keeps_repeated_ports_and_output_identity"): "//crates/g0-ir:visualization_test",
    ("//:external_weights_backends_test", "visualization_needs_no_weight_package"): "//crates/g0-ir:visualization_test",
}


RENAMED_TESTS = {
    # Rank-4 MatMul became supported (REQ-CUBECL-010); the Softmax rejection stays.
    ("//plugins/cubecl:session_test", "rank_four_matmul_and_nonlast_softmax_are_rejected"):
        "nonlast_softmax_is_rejected",
    ("//plugins/cubecl:profile_test", "phase_three_pins_actual_corpus_split"): "pins_actual_corpus_split",
    ("//plugins/cubecl:profile_test", "phase_three_executes_every_admitted_corpus_case"): "executes_every_admitted_corpus_case",
    ("//plugins/cubecl:session_test", "phase_two_rejects_unsupported_shapes_and_layouts"): "rejects_unsupported_shapes_and_layouts",
}


def regressions(previous, rows):
    """Keep earlier claims and every acceptance case, including pre-AP10 names."""
    entries = re.findall(r"^\| \[(REQ-[A-Z]+-\d{3})\](.+)\*\*(\w+)\*\* \|$", previous, re.M)
    if not entries or len(entries) != previous.count("\n| [REQ-"):
        raise ValueError("invalid baseline matrix")
    errors = []
    successors = {old: key for key, row in rows.items() for old in row["replaces"]}
    for key, body, state in entries:
        key = successors.get(key, key)
        if key not in rows:
            errors.append(f"{key}: removed requirement")
            continue
        row = rows[key]
        if state == "verified" and row["state"] != "verified":
            errors.append(f"{key}: verified -> {row['state']}")
        cases = {(t["label"], t["name"]) for t in row["tests"] if t["kind"] == "verifies"}
        old = re.findall(r"verifies · (?:`([^`]+)` · )?\[`([^`]+)`\]", body)
        if len(old) != body.count("verifies · ") or (state == "verified" and not old):
            raise ValueError(f"{key}: invalid baseline tests")
        for label, name in old:
            # Compare pre-rename evidence using today's target and function names.
            if label.startswith("//crates/graphir:"):
                label = label.replace("//crates/graphir:", "//crates/g0-ir:").replace("graphir_lib_test", "g0_ir_lib_test")
                name = name.replace("graphir", "g0_ir")
            elif label.startswith("python:plugins/"):
                label = label.replace("_to_graphir.py", "_to_g0_ir.py")
            moved = MOVED_TESTS.get((label, name))
            name = RENAMED_TESTS.get((label, name), name)
            if label in ("python:plugins/cross_framework/test_conversions.py",
                         "python:conformance/cross_framework/test_conversions.py"):
                label = "python:tools/testing/conformance/cross_framework/test_conversions.py"
            if label.startswith("//:") and any(target == "//crates/g0-ir:" + label[3:] for target, _ in cases):
                label = "//crates/g0-ir:" + label[3:]
            elif label.startswith("//vex-format:"):
                label = label.replace("//vex-format:", "//crates/vex-format:")

            if not any(n == name and (not label or target in (label, moved)) for target, n in cases):
                errors.append(f"{key}: lost acceptance test {label} {name}")
    return errors


def change_report(base, previous, current, rows):
    """Conservative file impact, plus changed Rust functions without a direct link."""
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=ROOT, text=True, errors="replace")

    links = defaultdict(set)
    declarations = set()
    for matrix_text in (previous, current):
        for key, body in re.findall(r"^\| \[(REQ-[A-Z]+-\d{3})\](.*)$", matrix_text, re.M):
            for path in re.findall(r"\(\.\./\.\./([^#)]+)#", body):
                links[path].add(key)
    for key, row in rows.items():
        for item in row["implementations"] + row["tests"]:
            declarations.add((item["filepath"], item["line"]))
        for path in re.findall(r"[\w./-]+\.\w+", row["source"]):
            links[path].add(key)

    tracked = git("diff", "--no-renames", "--name-only", "-z", base, "--").split("\0")
    new = git("ls-files", "--others", "--exclude-standard", "-z").split("\0")
    affected, gaps = [], []
    for path in sorted(set(tracked + new) - {"", MATRIX}):
        if links[path]:
            affected.append(f"{path}  {', '.join(sorted(links[path]))}")
        else:
            gaps.append(path)
        file = ROOT / path
        if not (links[path] and path.endswith(".rs") and file.is_file() and not file.is_symlink()):
            continue
        diff = git("diff", "--no-renames", "-U0", base, "--", path)
        hunks = re.findall(r"^@@ -[\d,]+ \+(\d+)(?:,(\d+))? @@", diff, re.M)
        lines = file.read_text().splitlines()
        changed = {line for start, count in hunks
                   for line in range(int(start), int(start) + int(count or 1))}
        function = None
        for number, line in enumerate(lines, 1):
            match = re.match(r"^(\s*)(?:pub(?:\(\w+\))? )?fn (\w+)", line)
            if match:
                function = (number, *match.groups())
            if function:
                start, indent, name = function
                if path in new or number in changed:
                    if (path, start) not in declarations:
                        gaps.append(f"{path}:{start}  {name}")
                    function = None
                elif line == indent + "}" or (match and line.endswith(("}", ";"))):
                    function = None

    notes = git("log", "--format=%(trailers:key=Trace-Note,valueonly)", f"{base}..HEAD")
    report = [f"## Requirement impact from {git('rev-parse', base).strip()}", ""]
    for title, items in (("Candidate requirements by file", affected),
                         ("Unlinked files or Rust functions", gaps),
                         ("Review notes", notes.splitlines())):
        report.extend([f"### {title}", ""])
        report.extend("    " + " ".join(item.splitlines()) for item in items if item.strip())
        if not any(item.strip() for item in items):
            report.append("None.")
        report.append("")
    return "\n".join(report)


def compare_baseline(rows):
    base = os.environ.get("G0_IR_BASE_REVISION") or "HEAD"
    if base == "0" * 40:
        base = "HEAD"
    if not subprocess.check_output(["git", "ls-tree", base, "--", MATRIX], cwd=ROOT):
        # A branch predating the first tracked matrix has no evidence to compare.
        base = "HEAD"
    previous = subprocess.check_output(["git", "show", f"{base}:{MATRIX}"], cwd=ROOT, text=True)
    current = (OUTPUT / "traceability.md").read_text()
    changes = unified_diff(previous.splitlines(True), current.splitlines(True), base, "current")
    (OUTPUT / "changes.diff").write_text("".join(changes))
    report = change_report(base, previous, current, rows)
    (OUTPUT / "impact.md").write_text(report)
    if summary := os.environ.get("GITHUB_STEP_SUMMARY"):
        with open(summary, "a") as stream:
            stream.write(report)
    errors = regressions(previous, rows)
    if errors:
        raise ValueError("\n".join(errors))


def python_results(tests, enabled, directory, *, onnx_enabled=False):
    results = {}
    for label in sorted({label for label, _ in tests if label.startswith("python:")}):
        names = {name for suite, name in tests if suite == label}
        start = datetime.now(timezone.utc).isoformat()
        path = label.split(":", 1)[1]
        is_onnx = path.startswith("plugins/onnx/")
        if enabled or (onnx_enabled and is_onnx):
            output = directory / (Path(path).name + ".json")
            if is_onnx:
                plugin = "onnx"
            else:
                plugin = "pytorch" if path.startswith("plugins/pytorch/") else "tensorflow"
            env = dict(os.environ, G0_IR_BIN=str(ROOT / "bazel-bin/crates/g0-ir/g0-ir"),
                       G0_IR_PLUGIN_BIN_DIRS=os.pathsep.join(
                           str(ROOT / "bazel-bin/plugins" / name) for name in ("pytorch", "tensorflow")
                       ))
            # Do not leak the Bazel development interpreter's import paths into
            # the separately locked ML environments.
            if "BUILD_WORKSPACE_DIRECTORY" in env:
                env.pop("PYTHONPATH", None)
            subprocess.run([ROOT / "plugins" / plugin / ".venv/bin/python", "-B",
                            ROOT / "tools/mantra/python_tests.py", path, output],
                           cwd=ROOT, env=env, check=True)
            cases = json.loads(output.read_text())
            if set(cases) != names:
                raise ValueError(f"{label}: Python case mismatch: {set(cases) ^ names}")
        else:
            reason = "Requires --onnx or --local-backends" if is_onnx else "Requires --local-backends"
            cases = {name: dict(status="skipped", reason=reason) for name in names}
        results[label] = dict(utc_date=start, cases=cases)
    return results


def release_results(native, enabled, published=False):
    results = {}
    start = datetime.now(timezone.utc).isoformat()
    for check, args in ((release.toolchains, ()), (release.inventory, (native,)),
                        (release.static_examples_contract, ()), (release.static_profile_contract, ()),
                        (release.static_allocation_evidence, ()),
                        (release.packaged_consumer, (OUTPUT / "candidate",)),
                        (release.published_consumer, (OUTPUT / "candidate",))):
        public = check is release.published_consumer
        if not enabled or (public and not published):
            flag = "--check-published" if public else "--check-release"
            results[check.__name__] = dict(status="skipped", reason=f"Requires {flag}")
            continue
        if public and results["packaged_consumer"]["status"] != "passed":
            results[check.__name__] = dict(status="skipped", reason="No tested candidate")
            continue
        try:
            files = check(*args)
            results[check.__name__] = dict(status="passed")
            if files:
                results[check.__name__]["candidate"] = files
        except (ValueError, subprocess.CalledProcessError) as error:
            results[check.__name__] = dict(status="failed", reason=str(error))
    return dict(utc_date=start, cases=results)


def runtime_metadata(native, argv, release_enabled, *, onnx_enabled=False):
    def command(*args):
        return subprocess.check_output(args, cwd=ROOT, text=True).strip()

    result = {"host": platform.platform(), "python": sys.version.split()[0],
              "rustc": command("rustc", "-vV"), "cargo": command("cargo", "--version"),
              "bazel": command("bazel", "--version")}
    # A translated macOS process can be detected; Linux guests need host context.
    if platform.system() == "Darwin":
        translated = subprocess.run(["sysctl", "-n", "sysctl.proc_translated"],
                                    capture_output=True, text=True)
        result["execution"] = "translated" if translated.stdout.strip() == "1" else "native macOS process"
        result["developer_dir"] = command("xcode-select", "-p")
        for key, args in (("sdk", ("xcrun", "--sdk", "macosx", "--show-sdk-version")),
                          ("xcode", ("xcodebuild", "-version"))):
            probe = subprocess.run(args, cwd=ROOT, capture_output=True, text=True)
            result[key] = probe.stdout.strip() if probe.returncode == 0 else "unavailable: " + probe.stderr.strip()
    else:
        result["execution"] = os.environ.get("G0_IR_EXECUTION_ENV", "Linux; host translation unspecified")
    if release_enabled:
        result["consumer_compilers"] = {
            version: command("rustc", "+" + version, "-vV") for version in ("1.85.0", "1.99.1")}
    if native["local_backends"]:
        for plugin, package in (("coreai", "coreai-core"), ("pytorch", "torch"), ("tensorflow", "tensorflow")):
            python = ROOT / "plugins" / plugin / ".venv/bin/python"
            result[plugin] = json.loads(command(python, "-B", "-c",
                "import json,sys,importlib.metadata as m; print(json.dumps(dict(python=sys.version, "
                f"package={package!r}, version=m.version({package!r}))))"))
    if onnx_enabled or native["local_backends"]:
        python = ROOT / "plugins/onnx/.venv/bin/python"
        result["onnx"] = json.loads(command(python, "-B", "-c",
            "import json,sys,importlib.metadata as m; "
            "print(json.dumps(dict(python=sys.version, packages={p:m.version(p) "
            "for p in ('onnx','onnxruntime','numpy','torch')})))"))
    if native["nm_lib_ffi"]:
        archive = next((arg.split("=", 1)[1] for arg in argv if arg.startswith("--nm-lib-archive=")), None)
        if archive is None:
            archive = argv[argv.index("--nm-lib-archive") + 1]
        path = Path(archive).resolve(strict=True)
        result["nm_lib"] = {"archive": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    return result


def seal_evidence(native):
    write_json("native-tests.json", native)
    files = ("coverage.json", "annotations.json", "test-runs.json", "native-tests.json",
             "traceability.md", "impact.md", "changes.diff")
    manifest = {name: hashlib.sha256((OUTPUT / name).read_bytes()).hexdigest() for name in files}
    for directory in ("report", "candidate"):
        for name, digest in release.candidate_files(OUTPUT / directory).items():
            manifest[f"{directory}/{name}"] = digest
    write_json("evidence.json", dict(revision=native["revision"], files=manifest))


def main(argv=()):
    OUTPUT.mkdir(parents=True, exist_ok=True)
    for path in OUTPUT.glob("traceability-*.md"):
        path.unlink()
    for name in ("coverage.json", "platform.json", "release.md", "traceability.md", "annotations.json", "test-runs.json",
                 "changes.diff", "impact.md", "evidence.json", "native-tests.json"):
        (OUTPUT / name).unlink(missing_ok=True)
    for path in (OUTPUT / "report", OUTPUT / "candidate"):
        if path.exists():
            shutil.rmtree(path)
    report = OUTPUT / "report"
    revision = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip()
    dirty = bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    records = catalog(ROOT)
    active = {key: row for key, row in records.items() if not row.get("deprecated")}
    files, tests = annotations(ROOT, records)
    rows = {key: row for key, row in active.items() if key.startswith("REQ-")}
    with tempfile.TemporaryDirectory(dir=OUTPUT) as tmp:
        published = "--check-published" in argv
        check_release = published or "--check-release" in argv
        platform_only = "--platform-only" in argv
        onnx_enabled = "--onnx" in argv
        cubecl_enabled = "--cubecl" in argv
        burn_enabled = "--burn" in argv
        coreai_enabled = "--coreai-native" in argv
        benchmark_args = [arg for arg in argv if arg.startswith("--coreai-benchmark-evidence=")]
        if len(benchmark_args) > 1 or (benchmark_args and not coreai_enabled):
            raise ValueError("one --coreai-benchmark-evidence=PATH requires --coreai-native")
        coreai_benchmark = Path(benchmark_args[0].split("=", 1)[1]).absolute() if benchmark_args else None
        argv = [arg for arg in argv if arg not in ("--check-release", "--check-published", "--platform-only", "--onnx", "--cubecl", "--burn")]
        argv = [arg for arg in argv if arg != "--coreai-native" and arg not in benchmark_args]
        if check_release and "--check-cargo" not in argv:
            argv.append("--check-cargo")
        native = run_tests(argv)
        validate_run(native)
        targets = dict(native["targets"], release=release_results(native, check_release, published))
        targets.update(python_results(tests, native["local_backends"], Path(tmp), onnx_enabled=onnx_enabled))
        targets.update(cubecl.results(ROOT, cubecl_enabled, tests))
        targets.update(burn.results(ROOT, burn_enabled, tests))
        targets.update(coreai_native.results(ROOT, coreai_enabled, coreai_benchmark, tests))
        runs = evidence(records, tests, targets, nm_lib_ffi=native["nm_lib_ffi"])
        print("Native test roles:", dict(classify_native(runs)))
        for row in rows.values():
            row["state"] = verdict(row)
        write_json("annotations.json", files)
        write_json("test-runs.json", runs)
        if revision != native["revision"]:
            raise ValueError("revision changed during test collection")
        versions = {tool: subprocess.check_output([tool, "--version"], cwd=ROOT, text=True).split()[1]
                    if shutil.which(tool) else "unavailable"
                    for tool in ("bazel", "rustc", "cargo")}
        host = {key: native[key] for key in ("revision", "platform", "arch", "local_backends", "nm_lib_ffi")}
        host.update(cubecl=cubecl_enabled, burn=burn_enabled, coreai_native=coreai_enabled, runtime=runtime_metadata(native, argv, check_release, onnx_enabled=onnx_enabled),
                    versions=versions, environment=os.environ.get("G0_IR_EXECUTION_ENV", platform.platform()),
                    test_sha256=hashlib.sha256((OUTPUT / "test-runs.json").read_bytes()).hexdigest())
        if platform_only:
            dirty |= bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
            write_json("platform.json", dict(**host, dirty=dirty))
            return int(bool(native["errors"] or any(row["state"] == "failed" for row in rows.values())))
        flags = ["--config=mantra", "--lockfile_mode=error", CLI]
        subprocess.run(["bazel", "build", *flags], cwd=ROOT, check=True)
        binary, = subprocess.check_output(["bazel", "cquery", *flags, "--output=files"],
                                         cwd=ROOT, text=True).splitlines()
        db = Path(tmp) / "mantra.db"
        mantra = [ROOT / binary, "--config-filepath", ROOT / "tools/mantra/mantra.json",
                  "--url", db.as_uri().replace("file:", "sqlite:", 1) + "?mode=rwc"]
        subprocess.run([*mantra, "collect"], cwd=ROOT, check=True)
        with sqlite3.connect(db) as connection:
            check_import(connection, records, files, runs, rows)
        subprocess.run([*mantra, "report", "--formats", "html", "--formats", "json",
                        "--output-dir", str(report)], cwd=ROOT, check=True)
    dirty |= bool(subprocess.check_output(["git", "status", "--porcelain"], cwd=ROOT))
    counts = Counter(row["state"] for row in rows.values())
    references = {key: row for key, row in active.items() if not key.startswith("REQ-")}
    write_json("coverage.json", dict(**host, dirty=dirty, counts=counts, requirements=rows, references=references))
    (OUTPUT / "traceability.md").write_text(matrix(records, rows))
    for domain in {key.split("-")[1] for key in rows}:
        subset = {key: row for key, row in rows.items() if key.split("-")[1] == domain}
        (OUTPUT / f"traceability-{domain}.md").write_text(matrix(records, subset))
    print(f"{len(tests)} linked tests, {len(rows)} requirements: {dict(counts)}")
    print(report / "index.html")
    print(OUTPUT / "traceability.md")
    compare_baseline(rows)
    seal_evidence(native)
    return int(bool(native["errors"] or counts["failed"]))


if __name__ == "__main__":
    enter_checkout()
    try:
        sys.exit(main(sys.argv[1:]))
    except (OSError, KeyError, ValueError, ET.ParseError, sqlite3.Error, subprocess.CalledProcessError) as error:
        sys.exit(f"Mantra: {error}")
