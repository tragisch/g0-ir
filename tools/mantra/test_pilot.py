from pathlib import Path
import re
import tempfile
import unittest
from unittest.mock import patch

from tools.mantra import pilot


class ErrorInventoryTests(unittest.TestCase):
    def test_public_variants_have_tests_or_exceptions(self):
        root = Path(__file__).resolve().parents[2]
        inventory = (root / "docs/requirements/error-inventory.md").read_text()
        expected = []
        for path in (root / "crates/g0-ir/src").rglob("*.rs"):
            for name, body in re.findall(r"pub enum (\w+Error) \{(.*?)^\}", path.read_text(), re.M | re.S):
                expected.extend((name, v) for v in re.findall(r"^    ([A-Z]\w+)", body, re.M))
        actual = []
        for name, section in re.findall(r"^## .+? \((\w+Error)\)\n(.*?)(?=^## |\Z)", inventory, re.M | re.S):
            for variant, evidence in re.findall(r"^\| `(\w+)` \| [^|\n]+ \| (.+) \|$", section, re.M):
                actual.append((name, variant))
                if not evidence.startswith("Exception. "):
                    test, path = re.fullmatch(r"\[`(\w+)`\]\(\.\./\.\./(crates/g0-ir/tests/\w+\.rs)\)", evidence).groups()
                    self.assertRegex((root / path).read_text(), rf"#\[test\]\s+fn {test}\(")
        self.assertCountEqual(expected, actual)


class PilotTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.docs = self.root / "docs/requirements/pilot.md"
        self.docs.parent.mkdir(parents=True)
        self.docs.write_text("""# `PRD-001`: Product
# `DES-STA-001`: Design
# `REQ-STA-001`: Test claim

- **Parents:** ["PRD-001"]
- **Design:** "DES-STA-001"
- **Source:** "Contract"
- **Method:** "Unit"

**Acceptance.** Exercise both cases.
""")
        self.records = pilot.catalog(self.root)
        self.row = self.records["REQ-STA-001"]
        self.src = self.root / "src/lib.rs"
        self.src.parent.mkdir()
        self.src.write_text("// links: DES-STA-001\n// satisfies: REQ-STA-001\npub fn f() {}\n")
        self.test = self.root / "tests/demo.rs"
        self.test.parent.mkdir()
        self.test.write_text("// verifies: REQ-STA-001\n#[test]\nfn example() {}\n")
        query = patch.object(pilot.subprocess, "check_output", return_value=b"""
            <query><rule class="rust_test" name="//:demo_test">
            <list name="srcs"><label value="//:tests/demo.rs"/></list></rule></query>""")
        self.query = query.start()
        self.addCleanup(query.stop)

    def test_bad_catalog(self):
        original = self.docs.read_text()
        for bad in (original * 2, original.replace('["PRD-001"]', '["PRD-002"]'),
                    original.replace('["PRD-001"]', '["DES-STA-001"]'),
                    original.replace('"DES-STA-001"', '"DES-STA-002"'),
                    original.replace("**Design:**", "**Missing:**"),
                    original.replace('"Contract"', '""'),
                    original.replace('"Unit"', '"Guess"'),
                    original.replace("Acceptance.", "Comment.")):
            self.docs.write_text(bad)
            with self.assertRaises(ValueError):
                pilot.catalog(self.root)

    def test_retirement_keeps_the_record_and_checks_the_successor(self):
        source = self.docs.read_text()
        old = source.replace("STA-001`: Test claim", "STA-001`: Test claim\n\n- **Deprecated:** true")
        self.docs.write_text(old)
        with self.assertRaisesRegex(ValueError, "successor"):
            pilot.catalog(self.root)
        successor = source[source.index("# `REQ-"):].replace("REQ-STA-001", "REQ-STA-002")
        self.docs.write_text(old + successor + '\n- **Replaces:** ["REQ-STA-001"]\n')
        row = pilot.catalog(self.root)["REQ-STA-002"]
        row["state"] = "skipped"
        baseline = "\n| [REQ-STA-001] old | **uncovered** |"
        self.assertFalse(pilot.regressions(baseline, {"REQ-STA-002": row}))
        prior = '\n| [REQ-STA-001] verifies · [`example`] | **verified** |'
        errors = pilot.regressions(prior, {"REQ-STA-002": row})
        self.assertEqual(len(errors), 2)

    def test_consolidation_resolves_original_criteria_and_design_markers(self):
        self.docs.write_text("""# `PRD-001`: Product
# `DES-STA-001`: Original design

- **Deprecated:** true
- **Consolidated:** true
- **Manual Verification:** true

# `DES-STA-002`: Shared design

- **Replaces:** ["DES-STA-001"]
- **Manual Verification:** true

# `REQ-STA-001`: Original claim

- **Deprecated:** true
- **Consolidated:** true
- **Parents:** ["PRD-001"]
- **Design:** "DES-STA-001"
- **Source:** "Contract"
- **Method:** "Unit"

**Acceptance.** See the successor.

# `REQ-STA-002`: Combined claim

- **Parents:** ["PRD-001"]
- **Design:** "DES-STA-002"
- **Source:** "Contract"
- **Method:** "Unit"
- **Replaces:** ["REQ-STA-001"]

## First criterion

**Acceptance.** Exercise the original case.

## Second criterion

**Acceptance.** Exercise the other case.
""")
        self.test.write_text("// clarifies: REQ-STA-002\n" + self.test.read_text() +
                             "\n// verifies: REQ-STA-002\n#[test]\nfn second() {}\n")
        records = pilot.catalog(self.root)
        row = records["REQ-STA-002"]
        self.assertEqual(row["acceptance"], "Exercise the original case.\nExercise the other case.")
        files, tests = pilot.annotations(self.root, records)
        self.assertEqual({name: markers for (_, name), (markers, _) in tests.items()},
                         {"example": {"REQ-STA-002": "clarifies", "REQ-STA-001": "verifies"},
                          "second": {"REQ-STA-002": "verifies"}})
        self.assertEqual(row["implementations"], records["REQ-STA-001"]["implementations"])
        self.assertEqual({key for file in files["files"] for trace in file["annotations"]["traces"]
                          for key in trace["ids"]}, {"DES-STA-001", "DES-STA-002", "REQ-STA-001", "REQ-STA-002"})
        target = dict(utc_date="2026-01-01T00:00:00Z", cases={
            "example": {"status": "passed"}, "second": {"status": "skipped"}})
        runs = pilot.evidence(records, tests, {"//:demo_test": target})
        example = runs["test_runs"][0]["test_cases"][0]
        self.assertEqual(example["verified_reqs"], ["REQ-STA-002"])
        self.assertEqual(example["properties"]["Criterion roles"],
                         ["clarifies REQ-STA-002", "verifies REQ-STA-001"])
        self.assertEqual(pilot.verdict(row), "skipped")
        # A semantic replacement must establish its own acceptance evidence.
        self.docs.write_text(self.docs.read_text().replace("- **Consolidated:** true\n", ""))
        with self.assertRaises(ValueError):
            pilot.annotations(self.root, pilot.catalog(self.root))

    def test_bad_links_and_declarations(self):
        source = self.src.read_text()
        for bad in (source.replace("STA-001", "STA-999"), source.splitlines()[1],
                    source.replace("// links: DES-STA-001\n", ""), source.replace("satisfies:", "verifies:")):
            self.src.write_text(bad)
            with self.assertRaises(ValueError):
                pilot.annotations(self.root, self.records)
        self.src.write_text(source)
        original = self.test.read_text()
        for bad in (original * 2, original.replace("#[test]\n", ""),
                    original.replace("verifies:", "verifies"), original.replace("fn example", "fn other\n")):
            self.test.write_text(bad)
            with self.assertRaises(ValueError):
                pilot.annotations(self.root, self.records)

    def test_expanded_bazel_sources_and_ambiguous_owners(self):
        self.query.return_value = b"<query/>"
        with self.assertRaisesRegex(ValueError, "owners"):
            pilot.annotations(self.root, self.records)
        self.query.return_value = b"""<query>
          <rule class="rust_library" name="//plugins/p:lib">
            <list name="srcs"><label value="//plugins/p:src/lib.rs"/></list></rule>
          <rule class="rust_test" name="//plugins/p:unit"><label name="crate" value="//plugins/p:lib"/></rule>
          <rule class="genrule" name="//:gen"><list name="srcs"><label value="//:tests/demo.rs"/></list></rule>
          <rule class="rust_test" name="//:first"><list name="srcs"><label value="//:gen"/></list></rule>
          <rule class="rust_test" name="//:second"><list name="srcs"><label value="//:tests/demo.rs"/></list></rule>
        </query>"""
        self.assertEqual(pilot.test_owners(self.root), {
            "plugins/p/src/lib.rs": {"//plugins/p:unit"}, "tests/demo.rs": {"//:first", "//:second"}})
        with self.assertRaisesRegex(ValueError, "owners"):
            pilot.annotations(self.root, self.records)

    def test_nested_plugin_tests_and_declarations(self):
        plugin = self.root / "plugins/p/src/lib.rs"
        plugin.parent.mkdir(parents=True)
        self.query.return_value = self.query.return_value.replace(b"//:tests/demo.rs", b"//plugins/p:src/lib.rs")
        self.test.unlink()
        for declaration in ("pub struct S;", "pub trait T {}", "pub type A = u8;", "fn f(&self) {}"):
            plugin.write_text(self.src.read_text().replace("pub fn f() {}", declaration) +
                              "    // verifies: REQ-STA-001\n    // libtest-module: inner::tests\n"
                              "    #[test]\n    fn example() {}\n")
            _, tests = pilot.annotations(self.root, self.records)
            self.assertIn(("//:demo_test", "inner::tests::example"), tests)
        plugin.write_text(plugin.read_text().replace("    // libtest-module: inner::tests\n", ""))
        with self.assertRaisesRegex(ValueError, "module"):
            pilot.annotations(self.root, self.records)

    def test_python_results_distinguish_skips_and_failed_subtests(self):
        import io
        from tools.mantra.python_tests import Results

        class Cases(unittest.TestCase):
            def test_run(self):
                pass

            def test_skip(self):
                self.skipTest("missing runtime")

            def test_bad(self):
                with self.subTest(direction="return"):
                    self.fail("mismatch")

        runner = unittest.TextTestRunner(stream=io.StringIO(), resultclass=Results)
        cases = runner.run(unittest.defaultTestLoader.loadTestsFromTestCase(Cases)).cases
        self.assertEqual({name: case["status"] for name, case in cases.items()},
                         dict(test_run="passed", test_skip="skipped", test_bad="failed"))
        label = "python:test_models.py"
        disabled = pilot.python_results({(label, "test_run"): None}, False, self.root)
        self.assertEqual(disabled[label]["cases"]["test_run"]["status"], "skipped")
        with patch.object(pilot.subprocess, "run") as run:
            (self.root / "test_models.py.json").write_text("{}")
            with self.assertRaisesRegex(ValueError, "case mismatch"):
                pilot.python_results({(label, "test_run"): None}, True, self.root)
            run.assert_called_once()

    def test_onnx_checks_can_run_without_other_local_backends(self):
        onnx = "python:plugins/onnx/test_corpus.py"
        other = "python:plugins/pytorch/test_models.py"
        tests = {(onnx, "test_run"): None, (other, "test_run"): None}
        (self.root / "test_corpus.py.json").write_text('{"test_run":{"status":"passed"}}')
        with patch.object(pilot.subprocess, "run") as run:
            results = pilot.python_results(tests, False, self.root, onnx_enabled=True)
        run.assert_called_once()
        self.assertIn("plugins/onnx/.venv/bin/python", str(run.call_args.args[0][0]))
        self.assertEqual(results[onnx]["cases"]["test_run"]["status"], "passed")
        self.assertEqual(results[other]["cases"]["test_run"]["status"], "skipped")

    def test_external_unit_test_shares_a_file_with_inline_traces(self):
        manifest = self.root / "tools/mantra/bindings.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text('{"src/lib.rs":{"    fn case(":["REQ-STA-001"]}}')
        self.src.write_text(self.src.read_text() + "mod tests {\n    #[test]\n    fn case() {\n    }\n}\n")
        self.query.return_value = self.query.return_value.replace(b"</list>", b'<label value="//:src/lib.rs"/></list>')
        files, tests = pilot.annotations(self.root, self.records)
        self.assertIn(("//:demo_test", "tests::case"), tests)
        self.assertEqual(len([f for f in files["files"] if f["filepath"] == "src/lib.rs"]), 1)

    def test_python_supplementary_binding_is_not_acceptance(self):
        manifest = self.root / "tools/mantra/bindings.json"
        manifest.parent.mkdir(parents=True)
        source = self.root / "tests/test_models.py"
        source.write_text("class Cases:\n    def test_example(self):\n        pass\n")
        manifest.write_text('{"tests/test_models.py":{"    def test_example(":{"clarifies":["REQ-STA-001"]}}}')
        _, tests = pilot.annotations(self.root, self.records)
        self.assertEqual(tests[("python:tests/test_models.py", "test_example")][0],
                         {"REQ-STA-001": "clarifies"})

    def test_external_binding_requires_unique_native_test(self):
        manifest = self.root / "tools/mantra/bindings.json"
        manifest.parent.mkdir(parents=True)
        manifest.write_text('{"tests/demo.rs":{"fn example(":["REQ-STA-001"]}}')
        self.test.write_text("#[test]\nfn example() {\n}\n")
        _, tests = pilot.annotations(self.root, self.records)
        self.assertEqual(tests["//:demo_test", "example"][1]["line"], 2)
        for bad in ("fn example() {", "", self.test.read_text() * 2):
            self.test.write_text(bad)
            with self.assertRaises(ValueError):
                pilot.annotations(self.root, self.records)

    def test_release_checks_require_explicit_execution_and_complete_inventory(self):
        native = dict(cargo_cases=1, counts={"passed": 1})
        with patch.object(pilot.release, "static_examples_contract", autospec=True, return_value=None), \
                patch.object(pilot.release, "static_profile_contract", autospec=True, return_value=None), \
                patch.object(pilot.release, "static_allocation_evidence", autospec=True, return_value=None), \
                patch.object(pilot.release, "toolchains", lambda: None), \
                patch.object(pilot.release, "packaged_consumer", lambda _: None):
            cases = pilot.release_results(native, False)["cases"]
            self.assertEqual({case["status"] for case in cases.values()}, {"skipped"})
            result = pilot.release_results(native, True)["cases"]["inventory"]
            self.assertEqual(result["status"], "failed")
            self.assertIn("Cargo discovery", result["reason"])

    def test_staged_registry_cannot_prove_public_availability(self):
        calls = []

        def packaged_consumer(candidate):
            self.assertEqual(candidate, pilot.OUTPUT / "candidate")

        def published_consumer(candidate):
            self.assertEqual(candidate, pilot.OUTPUT / "candidate")
            calls.append("public")
            raise ValueError("unpublished")

        with patch.object(pilot.release, "static_examples_contract", autospec=True, return_value=None), \
                patch.object(pilot.release, "static_profile_contract", autospec=True, return_value=None), \
                patch.object(pilot.release, "static_allocation_evidence", autospec=True, return_value=None), \
                patch.object(pilot.release, "toolchains", lambda: None), \
                patch.object(pilot.release, "inventory", lambda _: None), \
                patch.object(pilot.release, "packaged_consumer", packaged_consumer), \
                patch.object(pilot.release, "published_consumer", published_consumer):
            staged = pilot.release_results({}, True)["cases"]
            self.assertEqual(staged["published_consumer"]["status"], "skipped")
            self.assertEqual(calls, [])
            public = pilot.release_results({}, True, published=True)["cases"]
            self.assertEqual(public["published_consumer"]["status"], "failed")
            self.assertEqual(calls, ["public"])
            with patch.object(pilot.release, "packaged_consumer", autospec=True, side_effect=ValueError("broken")):
                failed = pilot.release_results({}, True, published=True)["cases"]
                self.assertEqual(failed["packaged_consumer"]["status"], "failed")
                self.assertEqual(failed["published_consumer"]["status"], "skipped")
                self.assertEqual(calls, ["public"])

    def test_only_disabled_ffi_may_lack_a_target(self):
        _, tests = pilot.annotations(self.root, self.records)
        ffi = {(label, "example"): next(iter(tests.values()))
               for label in pilot.NM_LIB_FFI_TARGETS}
        targets = {"//:demo_test": dict(utc_date="2026-01-01T00:00:00Z", cases={})}
        with self.assertRaisesRegex(ValueError, "missing annotated"):
            pilot.evidence(self.records, ffi, targets, nm_lib_ffi=True)
        runs = pilot.evidence(self.records, ffi, targets, nm_lib_ffi=False)
        for label in pilot.NM_LIB_FFI_TARGETS:
            run = next(run for run in runs["test_runs"] if run["name"] == label)
            self.assertEqual(run["test_cases"][0]["state"], "skipped")
        self.assertEqual(pilot.verdict(self.row), "skipped")

    def test_target_and_name_must_both_match(self):
        files, tests = pilot.annotations(self.root, self.records)
        self.assertEqual(len(files["files"]), 2)
        target = dict(utc_date="2026-01-01T00:00:00Z", cases={"example": {"status": "passed"}})
        with self.assertRaisesRegex(ValueError, "missing annotated"):
            pilot.evidence(self.records, tests, {"//:wrong_test": target})
        target["cases"]["example"]["status"] = "unknown"
        with self.assertRaisesRegex(ValueError, "unknown result"):
            pilot.evidence(self.records, tests, {"//:demo_test": target})
        target["cases"]["example"]["status"] = "ignored"
        runs = pilot.evidence(self.records, tests, {"//:demo_test": target})
        case = runs["test_runs"][0]["test_cases"][0]
        self.assertEqual(case["verified_reqs"], ["REQ-STA-001"])
        self.assertEqual(case["state"], "skipped")
        self.assertEqual(case["location"]["line"], 3)
        self.assertEqual(pilot.verdict(self.row), "skipped")

    def test_related_test_is_never_an_acceptance_result(self):
        self.row["gap"] = "missing assertion"
        self.test.write_text(self.test.read_text().replace("verifies", "clarifies"))
        _, tests = pilot.annotations(self.root, self.records)
        target = dict(utc_date="2026-01-01T00:00:00Z", cases={"example": {"status": "passed"}})
        runs = pilot.evidence(self.records, tests, {"//:demo_test": target})
        self.assertEqual(runs["test_runs"][0]["test_cases"][0]["verified_reqs"], [])
        self.assertEqual(pilot.verdict(self.row), "partial")

    def test_native_roles_require_an_exact_classification(self):
        helper = dict(name="ulp_distance_counts_representable_steps", verified_reqs=[])
        related = dict(name="related", verified_reqs=[], properties={"Supplementary requirements": ["REQ-STA-001"]})
        cases = [helper, related, dict(name="claim", verified_reqs=["REQ-STA-001"])]
        runs = dict(test_runs=[dict(name="//crates/g0-ir:conformance_corpus_test", test_cases=cases)])
        self.assertEqual(pilot.classify_native(runs), dict(acceptance=1, supplementary=1, technical=1))
        self.assertIn("Reason", helper["properties"])
        self.assertEqual(related["verified_reqs"], [])
        cases.pop(0)
        with self.assertRaisesRegex(ValueError, "stale technical"):
            pilot.classify_native(runs)
        cases.append(dict(name="unknown", verified_reqs=[]))
        with self.assertRaisesRegex(ValueError, "unclassified"):
            pilot.classify_native(runs)

    def test_all_acceptance_cases_must_pass(self):
        with self.assertRaisesRegex(ValueError, "missing implementation"):
            pilot.verdict(self.row)
        _, tests = pilot.annotations(self.root, self.records)
        with self.assertRaisesRegex(ValueError, "undocumented"):
            pilot.verdict(self.row)
        self.row["gap"] = "missing assertion"
        self.assertEqual(pilot.verdict(self.row), "uncovered")
        target = dict(utc_date="2026-01-01T00:00:00Z", cases={"example": {"status": "passed"}})
        with self.assertRaisesRegex(ValueError, "open gap"):
            pilot.evidence(self.records, tests, {"//:demo_test": target})
        self.row["gap"] = ""
        for state, expected in (("passed", "verified"), ("skipped", "skipped"), ("failed", "failed")):
            self.row["tests"].append(dict(kind="verifies", status=state))
            self.assertEqual(pilot.verdict(self.row), expected)

    def test_only_documented_plans_can_lack_implementation(self):
        self.row["planned"] = True
        with self.assertRaisesRegex(ValueError, "invalid planned"):
            pilot.verdict(self.row)
        self.row["gap"] = "pending implementation"
        self.assertEqual(pilot.verdict(self.row), "uncovered")
        pilot.annotations(self.root, self.records)
        with self.assertRaisesRegex(ValueError, "invalid planned"):
            pilot.verdict(self.row)

    def test_baseline_requires_each_acceptance_case_and_target(self):
        _, tests = pilot.annotations(self.root, self.records)
        target = dict(utc_date="2026-01-01T00:00:00Z", cases={"example": {"status": "passed"}})
        pilot.evidence(self.records, tests, {"//:demo_test": target})
        self.row["state"] = pilot.verdict(self.row)
        rows = {"REQ-STA-001": self.row}
        original = pilot.matrix(self.records, rows)
        self.assertFalse(pilot.regressions(original, rows))
        self.assertFalse(pilot.regressions(original.replace("`//:demo_test` · ", ""), rows))
        self.assertIn("removed requirement", pilot.regressions(original, {})[0])
        self.row["tests"][0]["label"] = "//:other"
        self.assertIn("lost acceptance", pilot.regressions(original, rows)[0])
        self.row["state"] = "skipped"
        self.assertIn("verified -> skipped", pilot.regressions(original, rows)[0])
        with self.assertRaisesRegex(ValueError, "invalid baseline"):
            pilot.regressions(original.replace("verifies", "unknown"), rows)

    def test_pre_rename_matrix_preserves_target_and_function_identity(self):
        for old_label, old_name, label, name in [
            ("//crates/graphir:graphir_lib_test", "check", "//crates/g0-ir:g0_ir_lib_test", "check"),
            ("//crates/graphir:external_plugins_test", "fails_graphir", "//crates/g0-ir:external_plugins_test", "fails_g0_ir"),
            ("python:plugins/pytorch/test_torch_to_graphir.py", "export", "python:plugins/pytorch/test_torch_to_g0_ir.py", "export"),
        ]:
            with self.subTest(label=label):
                old = f"\n| [REQ-CLI-001] verifies · `{old_label}` · [`{old_name}`] | **verified** |"
                case = dict(kind="verifies", name=name, label=label)
                rows = {"REQ-CLI-001": dict(tests=[case], replaces=[], state="verified")}
                self.assertFalse(pilot.regressions(old, rows))
                case["name"] = "different"
                self.assertIn("lost acceptance", pilot.regressions(old, rows)[0])

    def test_moved_visualization_case_requires_its_new_target(self):
        name = "vex_cli_writes_binary_only_after_validation"
        old = f"\n| [REQ-VEX-004] verifies · `//:simple_graphs_test` · [`{name}`] | **verified** |"
        case = dict(kind="verifies", name=name, label="//crates/g0-ir:visualization_test")
        rows = {"REQ-VEX-004": dict(tests=[case], replaces=[], state="verified")}
        self.assertFalse(pilot.regressions(old, rows))
        case["label"] = "//:other"
        self.assertIn("lost acceptance", pilot.regressions(old, rows)[0])

    def test_impact_includes_old_links_specs_and_unlinked_functions(self):
        self.src.write_text("pub fn f() {}\nfn helper() {\n    work();\n}\n")
        previous = "| [REQ-STA-001](../../docs/requirements/pilot.md#claim) [`test`](../../tests/old.rs#L1)"
        current = "| [REQ-STA-001](../../docs/architecture/state.md#design) [`f`](../../src/lib.rs#L1)"
        self.row.update(source="docs/spec/state.md / State", implementations=[dict(filepath="src/lib.rs", line=1)])
        files = ["src/lib.rs", "tests/old.rs", "docs/architecture/state.md",
                 "docs/requirements/pilot.md", "docs/spec/state.md"]
        with patch.object(pilot, "ROOT", self.root), patch.object(pilot.subprocess, "check_output",
                side_effect=["\0".join(files + [pilot.MATRIX]), "tests/new.rs\0",
                             "@@ -1 +1 @@\n@@ -3 +3 @@", "Preserves ordering\n", "abc"]):
            report = pilot.change_report("abc", previous, current, {"REQ-STA-001": self.row})
        for path in files:
            self.assertIn(f"{path}  REQ-STA-001", report)
        self.assertIn("tests/new.rs", report)
        self.assertIn("src/lib.rs:2  helper", report)
        self.assertNotIn("src/lib.rs:1", report)
        self.assertNotIn(pilot.MATRIX, report)
        self.assertIn("Preserves ordering", report)

    def test_only_complete_failed_runs_can_publish_diagnostics(self):
        report = dict(targets={"//:test": dict(status="FAILED", cases={"case": dict(status="failed")})},
                      errors=["//:test: test failed", "Bazel exited with 3"])
        pilot.validate_run(report)
        report["errors"].append("//:other: no test result")
        with self.assertRaisesRegex(ValueError, "inconsistent"):
            pilot.validate_run(report)

    def test_failed_collection_cannot_reuse_previous_coverage(self):
        output = self.root / "target/mantra"
        output.mkdir(parents=True)
        previous = output / "coverage.json"
        previous.write_text("{}")
        (output / "impact.md").write_text("stale")
        with patch.object(pilot, "OUTPUT", output), patch.object(pilot, "ROOT", self.root), \
                patch.object(pilot, "run_tests", side_effect=ValueError("broken log")):
            with self.assertRaisesRegex(ValueError, "broken log"):
                pilot.main()
        self.assertFalse(previous.exists())
        self.assertFalse((output / "impact.md").exists())
