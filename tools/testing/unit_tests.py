"""Run the development unit tests in the checkout using Bazel's interpreter."""

import os
import sys
from pathlib import Path
import unittest

ROOT = Path(os.environ.get("BUILD_WORKSPACE_DIRECTORY", Path(__file__).resolve().parents[2])).resolve()

if __name__ == "__main__":
    os.chdir(ROOT)
    sys.path.insert(0, str(ROOT))
    print(f"Development tests on Python {sys.version.split()[0]}", flush=True)
    unittest.main(module=None, argv=["unittest", "discover", "-s", "tools"])
