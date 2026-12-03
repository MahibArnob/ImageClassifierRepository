"""Checkpoint validation test suite.

Validates that all saved checkpoints can be loaded, produce valid output logits,
and have consistent metadata.
"""
import json
import unittest
from pathlib import Path

import torch

from src.models import GradCAM, build


class CheckpointValidationTests(unittest.TestCase):
    def test_checkpoints_validity_and_inference(self):
        ckpt_dir = Path("ckpt")
        if not ckpt_dir.exists():
            self.skipTest("No ckpt directory found")

        pt_files = sorted(ckpt_dir.glob("*.pt"))
        if not pt_files:
            self.skipTest("No checkpoint files found in ckpt/")

        # Test at least one or all existing checkpoints
        for pt_path in pt_files:
            json_path = pt_path.with_suffix(".json")
            self.assertTrue(json_path.exists(), f"Missing metadata JSON for {pt_path.name}")

            meta = json.loads(json_path.read_text())
            self.assertIn("arch", meta)
            self.assertIn("setup", meta)
            self.assertIn("hold_score", meta)

            ck = torch.load(pt_path, map_location="cpu")
            self.assertIn("state_dict", ck)
            self.assertIn("arch", ck)

            model = build(ck["arch"], ck["setup"], pretrained=False)
            model.load_state_dict(ck["state_dict"])
            model.eval()

            dummy = torch.randn(2, 3, 224, 224)
            with torch.no_grad():
                out = model(dummy)
            self.assertEqual(out.shape, (2, 10), f"Incorrect output shape for {pt_path.name}")

            probs = torch.softmax(out, dim=1)
            self.assertTrue(torch.allclose(probs.sum(dim=1), torch.ones(2), atol=1e-4))

            # Test GradCAM generation on this model
            cam = GradCAM(model)
            heatmap = cam.generate(dummy[:1])
            cam.remove_hooks()
            self.assertEqual(heatmap.shape, (224, 224))
            self.assertTrue((heatmap >= 0.0).all() and (heatmap <= 1.0).all())


if __name__ == "__main__":
    unittest.main()
