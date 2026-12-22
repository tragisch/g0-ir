from importlib.metadata import version
import json
from pathlib import Path
import sys
import tempfile
import unittest

import numpy as np
import onnx
import onnxruntime as ort

from corpus import generate, verify, verify_external_data


class CorpusTest(unittest.TestCase):
    def test_p0_profile_corpus(self):
        self.assertEqual((sys.version_info[:3], onnx.__version__, ort.__version__,
                          np.__version__, version("torch")),
                         ((3, 14, 7), "1.24.0", "1.32.0", "2.5.5", "2.14.1"))
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            verify(root, generate(root))
            verify_external_data(root)
            recorded = Path(__file__).with_name("model-inventory.json")
            self.assertEqual(json.loads((root / "inventory.json").read_text()),
                             json.loads(recorded.read_text()))
