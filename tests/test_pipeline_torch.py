"""Smoke test of the whole pipeline on tiny fake data (random noise images, random weights).

It checks that train -> score -> analyze run end to end and write their files. It does NOT check
accuracy. It is skipped when torch is not installed. Run it first on Colab:

    python -m unittest tests.test_pipeline_torch -v
"""
import tempfile
import unittest
from pathlib import Path

import numpy as np
from PIL import Image

try:
    import torch  # noqa: F401
    HAVE_TORCH = True
except ImportError:
    HAVE_TORCH = False

WNIDS = ["n01440764", "n02102040", "n02979186", "n03000684", "n03028079",
         "n03394916", "n03417042", "n03425413", "n03445777", "n03888257"]


@unittest.skipUnless(HAVE_TORCH, "torch is not installed")
class PipelineSmokeTest(unittest.TestCase):
    def test_train_score_analyze(self):
        from src import analyze, score, train

        with tempfile.TemporaryDirectory() as tmp:
            tmp = Path(tmp)
            rng = np.random.default_rng(0)
            for split, n in (("train", 20), ("val", 6)):
                for wnid in WNIDS:
                    folder = tmp / "data" / split / wnid
                    folder.mkdir(parents=True)
                    for i in range(n):
                        pixels = rng.integers(0, 255, (240, 260, 3), dtype=np.uint8)
                        Image.fromarray(pixels).save(folder / f"{i}.JPEG")

            data, ckpt, results = str(tmp / "data"), str(tmp / "ckpt"), str(tmp / "results")
            for setup in ("clean", "comp_aug"):
                train.main(["--data", data, "--setup", setup, "--lr", "0.01", "--seed", "0",
                            "--epochs", "1", "--batch-size", "16", "--workers", "0",
                            "--ckpt-dir", ckpt, "--no-pretrained"])
                self.assertTrue((Path(ckpt) / f"resnet18_{setup}_lr0.01_s0.pt").exists())

            score.main(["--data", data, "--ckpt-dir", ckpt, "--results", results, "--workers", "0",
                        "--codecs", "jpeg", "jpeg444", "--qualities", "50", "--batch-size", "16",
                        "--no-pretrained"])
            scores = Path(results) / "scores"
            self.assertEqual(sorted(p.name for p in scores.glob("*.npz")),
                             ["clean_0.npz", "jpeg444_50.npz", "jpeg_50.npz"])
            z = np.load(scores / "jpeg_50.npz")
            self.assertEqual(z["preds"].shape, (3, 60))  # zeroshot + 2 trained models, 60 test images
            self.assertTrue(np.isfinite(z["bpp"]).all())

            analyze.main(["--results", results, "--n-boot", "100"])
            self.assertTrue((Path(results) / "summary.csv").exists())
            self.assertTrue((Path(results) / "figures" / "accuracy_vs_bpp.png").exists())


if __name__ == "__main__":
    unittest.main()
