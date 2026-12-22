import hashlib
import json
import os
import subprocess
import unittest
from functools import partial
from unittest.mock import patch
from pathlib import Path
import tempfile

from tools.release import release


class ReleaseTests(unittest.TestCase):
    def test_paired_allocation_evidence_rejects_regressions_and_missing_workloads(self):
        release.static_allocation_evidence()
        path = release.ROOT / "benchmarks/results/scan-p3/macos-arm64-prepared-paired.json"
        original = Path.read_text
        data = json.loads(path.read_text())
        data["cases"]["delay_three"][0]["candidate"]["allocations"] += 1
        with patch.object(Path, "read_text", lambda p: json.dumps(data) if p == path else original(p)):
            with self.assertRaisesRegex(ValueError, "unequal paired allocations"):
                release.static_allocation_evidence()
            del data["cases"]["delay_three"]
            with self.assertRaisesRegex(ValueError, "incomplete paired allocation evidence"):
                release.static_allocation_evidence()

    def test_archive_rejects_missing_and_unexpected_files(self):
        source, _ = release.CRATES["vex-format"]
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for path in ("Cargo.toml", "Cargo.toml.orig", "Cargo.lock", ".cargo_vcs_info.json",
                         "LICENSE-APACHE", "LICENSE-MIT", "README.md", "CHANGELOG.md", "src/lib.rs",
                         "src/network.plist", "tests/network-v2.layout"):
                (root / path).parent.mkdir(exist_ok=True)
                (root / path).touch()
            release.check_archive_files("vex-format", source, root)
            (root / "src/network.plist").unlink()
            (root / "BUILD.bazel").touch()
            with self.assertRaisesRegex(ValueError, "missing .*network.plist.*unexpected .*BUILD.bazel"):
                release.check_archive_files("vex-format", source, root)

    def test_archive_check_compiles_examples_with_their_includes(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            (root / "Cargo.toml").write_text('[package]\nname = "demo"\nversion = "0.1.0"\nedition = "2021"\n')
            (root / "src").mkdir()
            (root / "src/lib.rs").touch()
            (root / "examples").mkdir()
            (root / "examples/benchmark.rs").write_text('include!("../benchmarks/measure.rs");')
            env = dict(os.environ, CARGO_TARGET_DIR=str(root / "target"))
            subprocess.run(["cargo", "+1.99.1", "generate-lockfile", "--offline"], cwd=root, env=env, check=True)
            capture = partial(subprocess.run, capture_output=True, text=True)
            with patch.object(release.subprocess, "run", capture), self.assertRaises(subprocess.CalledProcessError) as error:
                release.verify_archive(root, "1.99.1", env)
            self.assertIn("measure.rs", error.exception.stderr)
            self.assertIn("--all-targets", error.exception.cmd)

    def test_each_crate_needs_its_own_passing_target(self):
        labels = [label for _, label in release.CRATES.values()]
        targets = {label: {"cases": {"example": {"status": "passed"}}} for label in labels}
        native = dict(targets=targets, nm_lib_ffi=False, cargo_cases=1, counts={"passed": 2})
        release.inventory(native)
        targets[labels[-1]]["cases"]["example"]["status"] = "skipped"
        with self.assertRaisesRegex(ValueError, "missing passing"):
            release.inventory(native)

    def test_only_approved_registry_crates_can_be_normal_dependencies(self):
        packages = {
            "g0-ir": dict(name="g0-ir", manifest_path=str(release.CRATES["g0-ir"][0] / "Cargo.toml"),
                            dependencies=[]),
            "vex-format": dict(name="vex-format", version=release.VEX_VERSION,
                               source=release.REGISTRY_SOURCE, dependencies=[]),
        }
        edge = dict(name="vex-format", kind=None, source=release.REGISTRY_SOURCE,
                    req=f"={release.VEX_VERSION}")
        packages["g0-ir"]["dependencies"] = [edge]
        packages["vex-format"]["dependencies"] = [dict(kind="dev"), dict(kind="build")]
        release.check_dependencies(packages.values())
        for dependency in (dict(edge, name="unknown"), dict(edge, path="/elsewhere"),
                           dict(edge, source="registry+external"), dict(edge, req="*"),
                           dict(edge, optional=True), dict(edge, target="cfg(unix)")):
            packages["g0-ir"]["dependencies"] = [dependency]
            with self.subTest(dependency=dependency), self.assertRaisesRegex(ValueError, "unapproved"):
                release.check_dependencies(packages.values())
        packages["g0-ir"]["dependencies"] = [edge]
        packages["vex-format"]["dependencies"].append(dict(edge, name="indirect"))
        with self.assertRaisesRegex(ValueError, "unapproved"):
            release.check_dependencies(packages.values())

    def test_document_links_require_packaged_targets_and_anchors(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            readme = root / "README.md"
            spec = root / "spec.md"
            spec.write_text("# Document rules\n")
            readme.write_text("[rules](spec.md#document-rules)")
            release.check_document_links(root, [readme])
            for link in ("spec.md#missing", "excluded.md", "../outside.md"):
                readme.write_text(f"[bad]({link})")
                with self.assertRaises(ValueError):
                    release.check_document_links(root, [readme])

    def test_package_metadata_must_match_archive_version(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            (directory / "LICENSE").write_bytes((release.ROOT / "LICENSE").read_bytes())
            (directory / "CITATION.cff").write_text("version: 0.5.0\n  - name: tragisch\nlicense: MIT\n")
            package = dict(name="g0-ir", version="0.5.0", authors=["tragisch"],
                           license="MIT", documentation="https://docs.rs/g0-ir/0.5.0",
                           repository="https://github.com/tragisch/g0-ir", keywords=["graph"],
                           categories=["compilers"], description="G0-IR")
            release.check_package_metadata(package, directory)
            for field in ("repository", "keywords", "categories", "license"):
                with self.subTest(field=field), self.assertRaisesRegex(ValueError, "publication metadata"):
                    release.check_package_metadata(dict(package, **{field: None}), directory)
            with self.assertRaisesRegex(ValueError, "publication metadata"):
                release.check_package_metadata(dict(package, documentation="https://docs.rs/g0-ir/latest"), directory)
            (directory / "CITATION.cff").write_text("version: 0.5.0\n  - name: tragisch\nlicense: Apache-2.0\n")
            with self.assertRaisesRegex(ValueError, "citation metadata"):
                release.check_package_metadata(package, directory)
            (directory / "CITATION.cff").write_text("version: 0.4.0\n  - name: tragisch\nlicense: MIT\n")
            with self.assertRaisesRegex(ValueError, "citation metadata"):
                release.check_package_metadata(package, directory)

    def test_published_vex_format_retains_approved_license_metadata(self):
        with tempfile.TemporaryDirectory() as tmp:
            directory = Path(tmp)
            notice = b"fixture MIT license for vex-format"
            (directory / "LICENSE-MIT").write_bytes(notice)
            package = dict(name="vex-format", version="0.1.0", authors=["tragisch"],
                           license="MIT OR Apache-2.0", documentation="https://docs.rs/vex-format/0.1.0",
                           repository="https://github.com/tragisch/vex-format", keywords=["vex"],
                           categories=["encoding"], description="VeX format")
            with patch.object(release, "VEX_MIT_SHA256", hashlib.sha256(notice).hexdigest()):
                release.check_package_metadata(package, directory)
                (directory / "LICENSE-MIT").write_bytes(notice + b" altered")
                with self.assertRaisesRegex(ValueError, "inconsistent MIT license"):
                    release.check_package_metadata(package, directory)
            with self.assertRaisesRegex(ValueError, "publication metadata"):
                release.check_package_metadata(dict(package, license="MIT"), directory)
