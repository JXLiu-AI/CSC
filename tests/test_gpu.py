"""Optional regression for the exact CUDA environment, not a benchmark."""

import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from csc.dependencies import ROOT


@unittest.skipUnless(
    os.environ.get("CSC_TEST_DATA"), "set CSC_TEST_DATA to run the GPU check"
)
class TestGPU(unittest.TestCase):
    def test_first_cifar_batch(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "smoke"
            command = [
                sys.executable,
                "-m",
                "csc.evaluate",
                "--dataset",
                "cifar10",
                "--limit-batches",
                "1",
                "--data",
                str(Path(os.environ["CSC_TEST_DATA"]).resolve()),
                "--output",
                str(out),
            ]
            if checkpoint := os.environ.get("CSC_TEST_CHECKPOINT"):
                command.extend(["--checkpoint", str(Path(checkpoint).resolve())])
            subprocess.run(command, cwd=ROOT, check=True)
            result = json.loads((out / "result.json").read_text())
            self.assertEqual(result["seen"], 256)
            self.assertEqual(
                result["correct"],
                dict(clean_mv=202, clean=198, robust_mv=139, robust=164),
            )
