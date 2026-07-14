from __future__ import annotations

import importlib.util
import math
import tempfile
import unittest
from pathlib import Path


@unittest.skipUnless(importlib.util.find_spec("torch"), "requires the jepa extra")
class JEPASmokeTests(unittest.TestCase):
    def test_training_and_diagnostic(self) -> None:
        from noema.jepa import run_demo

        with tempfile.TemporaryDirectory() as tmpdir:
            output = Path(tmpdir) / "jepa.html"
            result = run_demo(output, steps=20)

            self.assertTrue(all(map(math.isfinite, result.losses)))
            self.assertLess(result.best_loss, result.initial_loss)
            self.assertLess(result.final_loss, result.initial_loss)
            self.assertFalse(result.target_has_grad)
            self.assertGreater(result.ema_delta, 0)
            self.assertGreater(result.target_variance, 1e-6)
            self.assertTrue(output.exists())
            diagnostic = output.read_text(encoding="utf-8")
            self.assertIn("Architecture-only image JEPA", diagnostic)
            self.assertIn("Target-latent PCA", diagnostic)


if __name__ == "__main__":
    unittest.main()
