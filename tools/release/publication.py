"""Build a self-contained, revisioned source and evidence archive."""
import argparse
from collections import Counter
import gzip
import io
import json
from pathlib import Path
import shutil
import subprocess
import sys
import tarfile
import tempfile

from tools.testing.native_tests import enter_checkout
from tools.testing import mutations
from tools.mantra import report
from tools.release import release


def overview(runs):
    first = runs[0][0]
    rows = first["requirements"]
    verified = {key for host, _ in runs for key, row in host["requirements"].items()
                if row["state"] == "verified"}
    lines = ["# G0-IR verification overview", "",
             f"Source revision `{first['revision']}`.", "",
             f"{len(rows)} active requirements, {len(verified)} verified in at least one reported environment.",
             "", "## Product goals", "", "| Goal | Verified in at least one run |",
             "| --- | ---: |"]
    for goal in sorted({row["parent"] for row in rows.values()}):
        keys = {key for key, row in rows.items() if row["parent"] == goal}
        lines.append(f"| {first['references'][goal]['title']} | {len(keys & verified)}/{len(keys)} |")
    lines.extend(["", "## Executed checks", "",
                  "| Run | Platform | Passed | Failed | Skipped | Evidence |",
                  "| --- | --- | ---: | ---: | ---: | --- |"])
    for i, (host, cases) in enumerate(runs, 1):
        counts = Counter(cases.values())
        lines.append(f"| R{i} | {host['platform']} {host['arch']} | {counts['passed']} | "
                     f"{counts['failed']} | {counts['skipped']} | [Mantra](../R{i}/report/index.html) |")
    lines.extend(["", "## Scope and limitations", "",
                  "Verification applies to the reported test cases and environments. "
                  "Cross-platform acceptance requires the full candidate comparison. "
                  "Optional runtime support is limited to the executed profiles and corpus cases.",
                  "", "- [Detailed results and platform scope](release.md)",
                  "- [Architecture and contract review](../../docs/verification/review.md)",
                  "- [Product contracts](../../docs/requirements/inventory.md)",
                  "- [Compatibility evidence](../../docs/verification/compatibility.md)",
                  "- [Backend corpus](../../docs/verification/backend-conformance.md#corpus-results)"])
    if rows.keys() - verified:
        lines.extend(["", "Requirements without passing evidence in the listed runs.", "",
                      *(f"- {key} {rows[key]['title']}" for key in sorted(rows.keys() - verified))])
    return "\n".join(lines) + "\n"


def check_native_scope(runs):
    required = {("Darwin", "arm64"), ("Linux", "x86_64")}
    native = [(host, cases) for host, cases in runs
              if (host["platform"], host["arch"], host.get("runtime", {}).get("execution")) in {
                  ("Darwin", "arm64", "native macOS process"),
                  ("Linux", "x86_64", "native Linux x86_64"),
              }]
    if {(host["platform"], host["arch"]) for host, _ in native} != required:
        raise ValueError("need native macOS arm64 and native Linux x86_64 evidence")
    report.check_platform_scope(native, required)


def copy_mutation_evidence(directory, destination, revision, root):
    saved = json.loads((directory / "report.json").read_text())
    expected = {f"{index:02}-REQ-{key}": (f"REQ-{key}", name, file, edits)
                for index, (key, name, file, *edits) in enumerate(mutations.faults(root), 1)}
    probes = saved["probes"]
    if (saved["revision"] != revision or saved["counts"] != {"detected": len(expected)}
            or len(probes) != len(expected) or {p["id"] for p in probes} != expected.keys()):
        raise ValueError("incomplete or mismatched mutation evidence")
    destination.mkdir()
    baseline = (directory / "baseline.log").read_text()
    for probe in probes:
        name = probe["test"]
        if ((probe["requirement"], name, probe["file"], probe["edits"]) != expected[probe["id"]]
                or probe["result"] != "detected" or f"test {name} ... ok" not in baseline):
            raise ValueError(f"invalid mutation evidence: {probe['id']}")
        log = directory / (probe["id"] + ".log")
        if mutations.verdict(3, log.read_text(), name) != "detected":
            raise ValueError(f"missing mutation failure: {probe['id']}")
        shutil.copyfile(log, destination / log.name)
    for name in ("report.json", "baseline.log"):
        shutil.copyfile(directory / name, destination / name)
    checksums = release.candidate_files(destination)
    (destination / "SHA256SUMS").write_text("".join(
        f"{digest}  {name}\n" for name, digest in sorted(checksums.items())))
    return len(expected)


def bundle(directories, destination, *, candidate=False, native=False, mutation_directory=None):
    if candidate and mutation_directory is None:
        raise ValueError("candidate archive requires complete mutation evidence")
    runs = [report.read_run(path, require_manifest=True) for path in directories]
    for host, _ in runs:
        report.check_catalog(host)
    details = report.candidate(runs) if candidate else report.release(runs)
    revision = runs[0][0]["revision"]
    if native:
        if not candidate:
            raise ValueError("--native requires --candidate")
        check_native_scope(runs)
        checkout = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=report.ROOT, text=True).strip()
        if checkout != revision:
            raise ValueError("native evidence does not match the candidate checkout")
    with tempfile.TemporaryDirectory() as temp:
        root = (Path(temp) / "G0-IR").resolve()
        root.mkdir()
        source = subprocess.check_output(["git", "archive", "--format=tar", revision], cwd=report.ROOT)
        with tarfile.open(fileobj=io.BytesIO(source)) as archive:
            for member in archive.getmembers():
                path = (root / member.name).resolve()
                if not path.is_relative_to(root) or not (member.isfile() or member.isdir()):
                    raise ValueError(f"unsupported source archive member {member.name}")
            archive.extractall(root)
        for i, directory in enumerate(directories, 1):
            target = root / "target" / f"R{i}"
            manifest = json.loads((directory / "evidence.json").read_text())
            for name in sorted(set(manifest["files"]) | {"evidence.json"}):
                path = target / name
                if not path.resolve().is_relative_to(target.resolve()):
                    raise ValueError(f"invalid evidence path {name}")
                path.parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(directory / name, path)
            report.read_run(target, require_manifest=True)
        public = root / "target/verification"
        public.mkdir(parents=True)
        summary = overview(runs)
        if mutation_directory is not None:
            count = copy_mutation_evidence(mutation_directory, public / "mutations", revision, root)
            summary += f"\n## Mutation checks\n\n{count} faults detected. [Revisioned report](mutations/report.json) and [checksums](mutations/SHA256SUMS).\n"
        (public / "overview.md").write_text(summary)
        (public / "release.md").write_text("\n".join(details) + "\n")
        release.check_document_links(root, sorted(root.rglob("*.md")))
        destination.parent.mkdir(parents=True, exist_ok=True)
        # Normalize archive metadata so identical saved runs render identical bytes.
        with destination.open("xb") as stream, gzip.GzipFile(fileobj=stream, mode="wb", filename="", mtime=0) as zipped:
            with tarfile.open(fileobj=zipped, mode="w") as archive:
                for path in sorted(root.rglob("*")):
                    info = archive.gettarinfo(str(path), arcname=str(path.relative_to(root.parent)))
                    info.uid = info.gid = info.mtime = 0
                    info.uname = info.gname = ""
                    info.mode = 0o755 if path.is_dir() or info.mode & 0o111 else 0o644
                    if path.is_file():
                        with path.open("rb") as content:
                            archive.addfile(info, content)
                    else:
                        archive.addfile(info)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--candidate", action="store_true")
    parser.add_argument("--native", action="store_true")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--mutations", type=Path)
    parser.add_argument("directories", type=Path, nargs="+")
    args = parser.parse_args()
    bundle(args.directories, args.output, candidate=args.candidate, native=args.native,
           mutation_directory=args.mutations)


if __name__ == "__main__":
    enter_checkout()
    try:
        main()
    except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
        sys.exit(f"Publication: {error}")
