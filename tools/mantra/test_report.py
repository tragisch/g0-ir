import hashlib
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.mantra import report
from tools.release import publication


class ReportTests(unittest.TestCase):
    def setUp(self):
        host = dict(revision="abc", platform="Linux", arch="x86_64", environment="translated",
                    versions=dict(bazel="9", rustc="1", cargo="1"), local_backends=True)
        cases = dict.fromkeys(report.CORPUS.values(), "skipped")
        cases["//plugins/coreai:coreai_unit_test", "profile"] = "passed"
        for name in ("toolchains", "inventory", "packaged_consumer", "published_consumer"):
            cases["release", name] = "passed"
        cases["release", "published_consumer"] = "failed"
        self.host, self.cases = host, cases

    def test_execution_is_independent_of_enabled_plugins(self):
        host, cases = self.host, self.cases
        lines = report.platforms([(host, cases)])
        self.assertIn("| R1 | 4 | 1 | 6 |" + " skipped |" * 6, lines)
        self.assertIn("| R1 | passed | passed | passed | failed |", lines)
        with self.assertRaisesRegex(ValueError, "revision"):
            report.platforms([(host, cases), (dict(host, revision="def"), cases)])

    def test_release_preserves_each_verdict_and_rejects_stale_results(self):
        def run(status, state):
            test = dict(kind="verifies", label="release", name="published_consumer",
                        filepath="check.py", line=1, status=status)
            row = dict(parent="PRD-001", title="Resolve", path="release.md", design="DES-REL-001",
                       planned=False, gap="", implementations=["consumer"], tests=[test], state=state)
            refs = {"PRD-001": dict(title="Deliver", path="product.md"),
                    "DES-REL-001": dict(title="Consumer", path="design.md")}
            host = dict(self.host, requirements={"REQ-REL-006": row}, references=refs, counts={state: 1})
            return host, {**self.cases, ("release", "published_consumer"): status}

        with self.assertRaisesRegex(ValueError, "Mantra run"):
            report.release([(self.host, self.cases)])
        runs = [run("skipped", "skipped"), run("passed", "verified")]
        lines = report.release(runs)
        self.assertIn("| PRD-001 Deliver | 0/1 | 1/1 |", lines)
        self.assertTrue(any("DES-REL-001" in line and line.endswith("| skipped | verified |") for line in lines))
        self.assertEqual(lines, report.release(runs))
        runs[1][1]["release", "published_consumer"] = "failed"
        with self.assertRaisesRegex(ValueError, "inconsistent evidence"):
            report.release(runs)

    def test_reject_dirty_or_mixed_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            data = b'{"test_runs":[]}'
            (directory / "test-runs.json").write_bytes(data)
            for dirty, digest in [(True, hashlib.sha256(data).hexdigest()), (False, "wrong")]:
                (directory / "platform.json").write_text(json.dumps(
                    dict(dirty=dirty, revision="abc", test_sha256=digest)))
                with self.assertRaisesRegex(ValueError, "clean revision"):
                    report.read_run(directory)

    @patch.object(report, "check_catalog")
    def test_candidate_requires_both_hosts_and_same_checked_files(self, _):
        refs = {"PRD-001": dict(title="Deliver", path="product.md"),
                "DES-REL-001": dict(title="Consumer", path="design.md")}
        test = dict(kind="verifies", label="release", name="packaged_consumer",
                    filepath="check.py", line=1, status="passed")
        row = dict(parent="PRD-001", title="Package", path="release.md", design="DES-REL-001",
                   planned=False, gap="", implementations=["consumer"], tests=[test], state="verified")
        files = {"g0-ir.crate": "a", "vex-format.crate": "b"}
        linux = dict(self.host, requirements={"REQ-REL-001": row}, references=refs,
                     counts={"verified": 1}, candidate=files)
        mac = dict(linux, platform="Darwin", arch="arm64")
        self.cases["release", "published_consumer"] = "skipped"
        runs = [(linux, self.cases), (mac, self.cases)]
        self.assertIn("## Identical candidate files", report.candidate(runs))
        with self.assertRaisesRegex(ValueError, "missing candidate platform"):
            report.candidate(runs[:1])
        planned = dict(row, title="Future feature", planned=True, gap="Planned implementation",
                       implementations=[], tests=[], state="uncovered")
        for host in (linux, mac):
            host["requirements"] = {**host["requirements"], "REQ-ROAD-001": planned}
            host["counts"] = {"verified": 1, "uncovered": 1}
        self.assertIn("The release scope contains 1 requirements. The report retains 1 explicitly planned requirements outside that scope.",
                      report.candidate(runs))
        # A partial in-scope requirement remains a blocker.
        partial = dict(row, title="Current feature", gap="Missing acceptance test",
                       tests=[dict(test, kind="clarifies")], state="partial")
        for host in (linux, mac):
            host["requirements"] = {**host["requirements"], "REQ-REL-002": partial}
            host["counts"] = {"verified": 1, "uncovered": 1, "partial": 1}
        with self.assertRaisesRegex(ValueError, "REQ-REL-002"):
            report.candidate(runs)
        for host in (linux, mac):
            del host["requirements"]["REQ-REL-002"]
            del host["counts"]["partial"]
        mac["candidate"] = {**files, "g0-ir.crate": "changed"}
        with self.assertRaisesRegex(ValueError, "different candidate"):
            report.candidate(runs)

    @patch.object(publication.mutations, "faults", return_value=[
        ("TYP-003", "probe", "src/graph.rs", "old", "new")])
    def test_mutation_evidence_requires_same_revision_and_named_failure(self, _):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            data = dict(revision="abc", counts={"detected": 1}, probes=[
                dict(id="01-REQ-TYP-003", requirement="REQ-TYP-003", test="probe",
                     file="src/graph.rs", edits=["old", "new"], result="detected")])
            (root / "report.json").write_text(json.dumps(data))
            (root / "baseline.log").write_text("test probe ... ok")
            log = root / "01-REQ-TYP-003.log"
            log.write_text("test probe ... FAILED\ntest result: FAILED. 0 passed; 1 failed;")
            self.assertEqual(publication.copy_mutation_evidence(root, root / "valid", "abc", root), 1)
            self.assertTrue((root / "valid/SHA256SUMS").is_file())
            with self.assertRaisesRegex(ValueError, "mismatched"):
                publication.copy_mutation_evidence(root, root / "wrong", "def", root)
            log.write_text("compile error")
            with self.assertRaisesRegex(ValueError, "missing mutation failure"):
                publication.copy_mutation_evidence(root, root / "invalid", "abc", root)

    def test_candidate_archive_must_match_test_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "candidate").mkdir()
            archive = directory / "candidate/g0-ir.crate"
            archive.write_bytes(b"tested")
            case = dict(name="packaged_consumer", state="passed",
                        properties={"Candidate SHA-256": report.candidate_files(archive.parent)})
            data = json.dumps(dict(test_runs=[dict(name="release", test_cases=[case])])).encode()
            (directory / "test-runs.json").write_bytes(data)
            (directory / "coverage.json").write_text(json.dumps(
                dict(dirty=False, revision="abc", test_sha256=hashlib.sha256(data).hexdigest())))
            report.read_run(directory)
            archive.write_bytes(b"changed")
            with self.assertRaisesRegex(ValueError, "checksum mismatch"):
                report.read_run(directory)

    def test_core_requirement_must_pass_on_each_platform(self):
        rows = {"REQ-OPS-059": {"state": "verified"}}
        mac = dict(self.host, platform="Darwin", arch="arm64", requirements=rows)
        linux = dict(self.host, requirements={"REQ-OPS-059": {"state": "skipped"}})
        with self.assertRaisesRegex(ValueError, "REQ-OPS-059"):
            report.check_platform_scope([(mac, {}), (linux, {})], {("Darwin", "arm64"), ("Linux", "x86_64")})

    def test_manifest_rejects_altered_report(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            for name in ("coverage.json", "annotations.json", "test-runs.json", "native-tests.json",
                         "traceability.md", "impact.md", "changes.diff", "report/index.html"):
                path = directory / name
                path.parent.mkdir(exist_ok=True)
                path.write_text(name)
            manifest = dict(revision="abc", files=report.candidate_files(directory))
            (directory / "evidence.json").write_text(json.dumps(manifest))
            report.check_manifest(directory, {"revision": "abc"})
            (directory / "report/index.html").write_text("different")
            with self.assertRaisesRegex(ValueError, "altered evidence"):
                report.check_manifest(directory, {"revision": "abc"})

    def test_runtime_metadata_is_rendered(self):
        host = dict(self.host, runtime={"execution": "Linux via Rosetta", "nm_lib": {"sha256": "abc"}})
        text = "\n".join(report.platforms([(host, self.cases)]))
        self.assertIn("Linux via Rosetta", text)
        self.assertIn('"sha256": "abc"', text)

    def test_public_overview_keeps_unverified_claims_and_run_results_visible(self):
        rows = {"REQ-REL-001": {"parent": "PRD-001", "state": "verified", "title": "Consumer"},
                "REQ-REL-006": {"parent": "PRD-001", "state": "skipped", "title": "Published"}}
        host = dict(self.host, requirements=rows, references={"PRD-001": {"title": "Distribution"}})
        text = publication.overview([(host, self.cases)])
        self.assertIn("Distribution | 1/2", text)
        self.assertIn("REQ-REL-006 Published", text)
        self.assertIn("../R1/report/index.html", text)

    def test_native_candidate_requires_both_native_platforms_and_core_acceptance(self):
        rows = {"REQ-OPS-059": {"state": "verified"}}
        mac = dict(self.host, platform="Darwin", arch="arm64", requirements=rows,
                   runtime={"execution": "native macOS process"})
        linux = dict(self.host, requirements=rows, runtime={"execution": "Ubuntu via Rosetta"})
        with self.assertRaisesRegex(ValueError, "native Linux"):
            publication.check_native_scope([(mac, {}), (linux, {})])
        linux["runtime"]["execution"] = "native Linux x86_64"
        publication.check_native_scope([(mac, {}), (linux, {})])
        linux["requirements"] = {"REQ-OPS-059": {"state": "skipped"}}
        with self.assertRaisesRegex(ValueError, "REQ-OPS-059"):
            publication.check_native_scope([(mac, {}), (linux, {})])
