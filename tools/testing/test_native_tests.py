import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from tools.testing.native_tests import GENERATED, ROOT, cargo_inventory, collect, compare_inventory, parse_log


LOG = """running 3 tests
test one ... ok
test optional ... ok
test disabled ... ignored, manual

successes:

---- optional stdout ----
skipping: backend unavailable

test result: ok. 2 passed; 0 failed; 1 ignored; 0 measured; 0 filtered out; finished in 0.01s
"""


class NativeTests(unittest.TestCase):
    def test_skip_is_distinct_from_pass_and_ignore(self):
        cases = parse_log(LOG)
        self.assertEqual(cases["one"]["status"], "passed")
        self.assertEqual(cases["optional"], {"status": "skipped", "reason": "backend unavailable"})
        self.assertEqual(cases["disabled"], {"status": "ignored", "reason": "manual"})

    def test_invalid_or_incomplete_log_is_rejected(self):
        for log in (LOG + "test one ... ok\n", LOG.replace("2 passed", "3 passed"),
                    LOG.replace("0 filtered", "1 filtered"), LOG.split("test result")[0]):
            with self.assertRaises(ValueError):
                parse_log(log)

    def test_interleaved_native_logs_recover_only_reported_successes(self):
        log = """running 2 tests
12:00 DEBUG native: test one ... ok
test optional ... 12:00 DEBUG native: backend
ok

successes:

---- optional stdout ----
skipping: backend unavailable

successes:
    one
    optional

test result: ok. 2 passed; 0 failed; 0 ignored; 0 measured; 0 filtered out; finished in 0.01s
"""
        self.assertEqual(parse_log(log), {
            "one": {"status": "passed"},
            "optional": {"status": "skipped", "reason": "backend unavailable"},
        })
        for invalid in (log.replace("    optional\n", "    one\n"),
                        log.replace("test optional ...", "debug optional ..."),
                        log.replace("2 passed", "1 passed"),
                        log.replace("0 filtered", "1 filtered")):
            with self.assertRaisesRegex(ValueError, "incomplete or filtered"):
                parse_log(invalid)

    def test_failed_result_is_retained_and_duplicate_run_is_an_error(self):
        with tempfile.TemporaryDirectory() as tmp:
            log = Path(tmp) / "test log"
            log.write_text(LOG.replace("one ... ok", "one ... FAILED")
                           .replace("ok. 2 passed; 0 failed", "FAILED. 1 passed; 1 failed"))
            event = json.dumps({"id": {"testResult": {"label": "//:lib"}},
                                "testResult": {"status": "FAILED", "testAttemptStart": "2026-01-01T00:00:00Z",
                                               "testActionOutput": [
                                    {"name": "test.log", "uri": log.as_uri()}]}})
            targets, errors = collect([event, event])
            self.assertEqual(targets["//:lib"]["cases"]["one"]["status"], "failed")
            self.assertEqual(len(errors), 2)

    def test_cached_results_are_rejected(self):
        for flags in ({"cachedLocally": True}, {"executionInfo": {"cachedRemotely": True}}):
            event = json.dumps({"id": {"testResult": {"label": "//:lib"}},
                                "testResult": {"status": "PASSED", **flags}})
            self.assertEqual(collect([event])[1], ["//:lib: cached result"])

    def test_missing_target_is_an_error(self):
        event = json.dumps({"id": {"targetConfigured": {"label": "//:lib"}},
                            "configured": {"targetKind": "rust_test rule"}})
        self.assertIn("//:lib: no test result", collect([event])[1])

    def test_inventory_compares_test_names_within_targets(self):
        targets = {GENERATED[0]: {"cases": {GENERATED[1]: {}}},
                   "//:a": {"cases": {"same": {"status": "skipped"}}}}
        self.assertEqual(compare_inventory(targets, {("//:a", "same")}), [])
        self.assertEqual(compare_inventory(targets, {("//:b", "same")}),
                         ["missing from Bazel: //:b same", "only in Bazel: //:a same"])

    def test_generated_test_must_still_run(self):
        self.assertEqual(len(compare_inventory({}, set())), 1)

    def test_inventory_uses_the_bazel_owner_of_the_cargo_source(self):
        artifact = json.dumps(dict(reason="compiler-artifact", profile={"test": True},
                                   executable="libtest", target={"src_path": str(ROOT / "src/lib.rs")}))
        owners = {"src/lib.rs": {"//:custom"}}
        with patch("tools.testing.native_tests.test_owners", return_value=owners), \
                patch("tools.testing.native_tests.subprocess.check_output", side_effect=[artifact, "nested::a: test"] * 2):
            self.assertEqual(cargo_inventory(None), {("//:custom", "nested::a")})
            owners["src/lib.rs"].add("//:second")
            with self.assertRaisesRegex(ValueError, "expected one Bazel test owner"):
                cargo_inventory(None)
