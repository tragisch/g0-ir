"""Collect real unittest outcomes in the backend interpreter, including subtest failures."""
import json
from pathlib import Path
import sys
import unittest


class Results(unittest.TextTestResult):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.cases = {}

    def startTest(self, test):
        super().startTest(test)
        name = test.id().split(".")[-1]
        if name in self.cases:
            raise ValueError(f"duplicate Python case {name}")
        self.cases[name] = dict(status="failed")

    def addSuccess(self, test):
        super().addSuccess(test)
        self.cases[test.id().split(".")[-1]] = dict(status="passed")

    def addSkip(self, test, reason):
        super().addSkip(test, reason)
        self.cases[test.id().split(".")[-1]] = dict(status="skipped", reason=reason)


if __name__ == "__main__":
    path = Path(sys.argv[1])
    suite = unittest.defaultTestLoader.discover(str(path.parent), pattern=path.name)
    result = unittest.TextTestRunner(resultclass=Results, verbosity=2).run(suite)
    if not result.testsRun or (not result.wasSuccessful() and
                               not any(c["status"] == "failed" for c in result.cases.values())):
        sys.exit("incomplete Python test run")
    Path(sys.argv[2]).write_text(json.dumps(result.cases))
