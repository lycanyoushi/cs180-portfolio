"""Regression coverage for the runner's resumable output cache."""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import numpy as np
from PIL import Image

import main as runner
from alignment import Settings


class RunnerTests(unittest.TestCase):
    def test_resume_requires_matching_execution_fingerprint(self):
        a = np.random.default_rng(27).integers(0, 256, (41, 47), dtype=np.uint8)
        g = np.roll(a, (1, -2), axis=(0, 1))
        r = np.roll(a, (-1, 1), axis=(0, 1))
        settings = Settings(coarse_radius=2)
        fingerprint = runner.execution_fingerprint()
        with TemporaryDirectory(prefix="cs180-runner-") as directory:
            root = Path(directory)
            source = root / "sample.png"
            Image.fromarray(np.vstack((a, g, r))).save(source)
            output = root / "outputs"
            with patch.object(runner, "execution_fingerprint", return_value=fingerprint) as identify, \
                    patch.object(runner, "align_channels", wraps=runner.align_channels) as align:
                first = runner.run_image(source, output, settings=settings, method="single")
                reused = runner.run_image(source, output, settings=settings, method="single", resume=True)
                self.assertEqual(align.call_count, 1)
                self.assertEqual(reused, first)

                changed = {**fingerprint, "sha256": "changed-implementation-or-runtime"}
                identify.return_value = changed
                recomputed = runner.run_image(source, output, settings=settings, method="single", resume=True)
                self.assertEqual(align.call_count, 2)
                self.assertEqual(recomputed["execution_fingerprint"], changed)
                self.assertEqual(recomputed["green_dy_dx"], [-1, 2])
                self.assertEqual(recomputed["red_dy_dx"], [1, -1])


if __name__ == "__main__":
    unittest.main()
