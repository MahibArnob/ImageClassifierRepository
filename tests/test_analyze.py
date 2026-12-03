"""Run analyze.py on made-up predictions where we know the right answer."""
import csv
import json
import tempfile
import unittest
from pathlib import Path

import numpy as np

from src import analyze

N, N_CLASSES = 800, 10


def fake_predictions(rng, labels, p_correct):
    wrong = (labels + rng.integers(1, N_CLASSES, size=len(labels))) % N_CLASSES
    return np.where(rng.random(len(labels)) < p_correct, labels, wrong).astype(np.int16)


class AnalyzeTests(unittest.TestCase):
    def test_end_to_end_on_fake_scores(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, N_CLASSES, size=N)
        # (name, setup, lr, seed, holdout score). lr 0.01 must win for both setups.
        models = [("zeroshot", "zeroshot", None, None, None)]
        for setup, good in (("clean", 0.70), ("comp_aug", 0.80)):
            for lr, hold in ((0.01, good), (0.03, good - 0.1)):
                for seed in (0, 1, 2):
                    models.append((f"{setup}_lr{lr:g}_s{seed}", setup, lr, seed, hold))
        names = [m[0] for m in models]

        # Accuracy on clean images, and under heavy JPEG (q10). The method is better when images are compressed.
        accuracy = {
            "clean": {"zeroshot": 0.95, "clean": 0.97, "comp_aug": 0.96},
            "jpeg_10": {"zeroshot": 0.50, "clean": 0.60, "comp_aug": 0.90},
            "jpeg_95": {"zeroshot": 0.94, "clean": 0.96, "comp_aug": 0.96},
            "jpeg444_10": {"zeroshot": 0.55, "clean": 0.65, "comp_aug": 0.91},
        }
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp)
            (res / "scores").mkdir()
            (res / "models.json").write_text(json.dumps([
                {"name": n, "arch": "resnet18", "setup": s, "lr": lr, "seed": seed, "hold_score": hold}
                for n, s, lr, seed, hold in models]))
            for cond, accs in accuracy.items():
                codec, q = ("clean", 0) if cond == "clean" else cond.rsplit("_", 1)
                preds = np.stack([fake_predictions(rng, labels, accs[m[1]]) for m in models])
                bpp = np.full(N, float("nan")) if cond == "clean" else np.full(N, 8 * int(q) / 100 + 0.3)
                np.savez_compressed(res / "scores" / f"{codec}_{q}.npz", models=np.array(names),
                                    labels=labels, bpp=bpp, preds=preds)

            analyze.main(["--results", str(res), "--n-boot", "300", "--per-class", "jpeg:10"])

            def read(name):
                with open(res / name) as f:
                    return list(csv.DictReader(f))

            lr_rows = read("lr_selection.csv")
            self.assertEqual({(r["setup"], r["lr"]) for r in lr_rows if r["chosen"] == "True"},
                             {("clean", "0.01"), ("comp_aug", "0.01")})

            summary = read("summary.csv")
            seed_summary = read("seed_summary.csv")
            def get(setup, codec, q):
                return next(r for r in summary if (r["setup"], r["codec"], int(r["quality"])) == (setup, codec, q))
            self.assertEqual(int(get("clean", "jpeg", 10)["n_seeds"]), 3)
            self.assertGreater(float(get("comp_aug", "jpeg", 10)["acc"]), float(get("clean", "jpeg", 10)["acc"]))
            self.assertGreater(float(get("clean", "jpeg", 10)["drop"]), 0.2)
            self.assertEqual(float(get("clean", "clean", 0)["drop"]), 0.0)
            self.assertEqual(len(seed_summary), 2 * 4 * 3)
            clean_jpeg_seeds = [r for r in seed_summary
                                if r["setup"] == "clean" and r["codec"] == "jpeg" and r["quality"] == "10"]
            self.assertEqual({r["seed"] for r in clean_jpeg_seeds}, {"0", "1", "2"})
            self.assertAlmostEqual(
                np.mean([float(r["acc"]) for r in clean_jpeg_seeds]),
                float(get("clean", "jpeg", 10)["acc"]),
                places=4,
            )

            paired = read("paired_method_vs_B.csv")
            mean_row = next(r for r in paired if r["codec"] == "jpeg" and r["quality"] == "10" and r["seed"] == "mean")
            self.assertGreater(float(mean_row["ci_lo"]), 0)  # method clearly better at q10
            self.assertEqual(sum(r["codec"] == "jpeg" and r["quality"] == "10" for r in paired), 4)  # mean + 3 seeds

            chroma = read("chroma_subsampling.csv")
            self.assertEqual({r["setup"] for r in chroma}, {"zeroshot", "clean", "comp_aug"})
            self.assertEqual(len(read("per_class.csv")), 3 * N_CLASSES)
            self.assertTrue((res / "figures" / "accuracy_vs_bpp.png").stat().st_size > 5000)
            self.assertTrue((res / "figures" / "method_minus_B_vs_bpp.png").stat().st_size > 5000)

    def test_mismatched_model_sets_are_refused(self):
        rng = np.random.default_rng(0)
        labels = rng.integers(0, N_CLASSES, size=50)
        with tempfile.TemporaryDirectory() as tmp:
            res = Path(tmp)
            (res / "scores").mkdir()
            (res / "models.json").write_text(json.dumps([{"name": n, "setup": "zeroshot"} for n in ("a", "b")]))
            for cond, names in (("clean_0", ["a"]), ("jpeg_10", ["a", "b"])):
                np.savez_compressed(res / "scores" / f"{cond}.npz", models=np.array(names), labels=labels,
                                    bpp=np.zeros(50), preds=np.zeros((len(names), 50), dtype=np.int16))
            with self.assertRaises(SystemExit):
                analyze.main(["--results", str(res), "--n-boot", "50"])


if __name__ == "__main__":
    unittest.main()
