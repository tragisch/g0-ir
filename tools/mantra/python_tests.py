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


def require_all(cases, expected):
    missing = expected - cases.keys()
    unexpected = cases.keys() - expected
    unsuccessful = {name: case["status"] for name, case in cases.items()
                    if case["status"] != "passed"}
    if missing or unexpected or unsuccessful:
        raise ValueError(f"mandatory ONNX tests: missing={sorted(missing)}, "
                         f"unexpected={sorted(unexpected)}, unsuccessful={unsuccessful}")


def run_onnx_suite():
    root = Path(__file__).resolve().parents[2]
    bindings = json.loads((root / "tools/mantra/bindings.json").read_text())
    expected = {prefix.split("def ", 1)[1].removesuffix("(")
                for path, declarations in bindings.items()
                if path.startswith("plugins/onnx/test_")
                for prefix in declarations}
    if not expected:
        raise ValueError("no mandatory ONNX tests declared")
    suite = unittest.defaultTestLoader.discover(str(root / "plugins/onnx"))
    result = unittest.TextTestRunner(resultclass=Results, verbosity=2).run(suite)
    require_all(result.cases, expected)
    if not result.wasSuccessful():
        raise ValueError("ONNX test setup or teardown failed")


if __name__ == "__main__":
    if sys.argv[1:] == ["--onnx"]:
        try:
            run_onnx_suite()
        except ValueError as error:
            sys.exit(str(error))
        sys.exit(0)
    path = Path(sys.argv[1])
    suite = unittest.defaultTestLoader.discover(str(path.parent), pattern=path.name)
    result = unittest.TextTestRunner(resultclass=Results, verbosity=2).run(suite)
    if not result.testsRun or (not result.wasSuccessful() and
                               not any(c["status"] == "failed" for c in result.cases.values())):
        sys.exit("incomplete Python test run")
    Path(sys.argv[2]).write_text(json.dumps(result.cases))
