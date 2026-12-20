from collections import Counter
import unittest

from tools.testing import mutations
from tools.mantra import pilot


class MutationTests(unittest.TestCase):
    def test_catalog_matches_sources_and_documented_counts(self):
        counts = Counter()
        records = pilot.catalog(pilot.ROOT)
        for key, _, file, *edits in mutations.faults(pilot.ROOT):
            source = (pilot.ROOT / file).read_text()
            self.assertNotEqual(source, mutations.mutate(source, edits))
            requirement = "REQ-" + key
            self.assertIn(requirement, records)
            self.assertFalse(records[requirement].get("deprecated"))
            counts[requirement] += 1
        doc = (pilot.ROOT / "docs/verification/README.md").read_text()
        table = doc.split("## Mutation checks")[1].split("\n## ")[0]
        self.assertIn(
            f"The catalog contains {sum(counts.values())} probes across {len(counts)} active requirements.",
            table,
        )

    def test_each_probe_has_one_test_for_its_active_requirement(self):
        records = pilot.catalog(pilot.ROOT)
        aliases = pilot.consolidated_successors(records)
        _, tests = pilot.annotations(pilot.ROOT, records)
        for key, name, *_ in mutations.faults(pilot.ROOT):
            requirement = "REQ-" + key
            targets = [label for (label, test), (links, _) in tests.items()
                       if test == name and any(aliases.get(link, link) == requirement
                                               and kind == "verifies"
                                               for link, kind in links.items())]
            self.assertEqual(len(targets), 1, (requirement, name, targets))

    def test_only_the_expected_failure_counts(self):
        failure = "test probe ... FAILED\ntest result: FAILED. 0 passed; 1 failed;"
        passed = "test probe ... ok\ntest result: ok. 1 passed; 0 failed;"
        self.assertEqual(mutations.verdict(3, failure, "probe"), "detected")
        self.assertEqual(mutations.verdict(0, passed, "probe"), "survived")
        self.assertEqual(mutations.verdict(3, failure, "other"), "invalid")
        self.assertEqual(mutations.verdict(1, "compile error", "probe"), "invalid")
        self.assertEqual(mutations.verdict(0, "0 passed; 0 failed", "probe"), "invalid")
        with self.assertRaises(ValueError):
            mutations.mutate("aa", ["a", "b"])
