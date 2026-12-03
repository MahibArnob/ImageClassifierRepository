import math
import unittest

import numpy as np

from src.splits import holdout_split
from src.stats import accuracy_ci, boot_indices, cohens_d, mcnemar_test, paired_diff_ci, per_class_mean


class SplitTests(unittest.TestCase):
    def test_sizes_and_no_overlap(self):
        fit, hold = holdout_split(9469)
        self.assertEqual(len(hold), 947)
        self.assertEqual(len(fit) + len(hold), 9469)
        self.assertEqual(len(set(fit) & set(hold)), 0)

    def test_same_every_time(self):
        a, b = holdout_split(500), holdout_split(500)
        self.assertTrue(np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))


class BootstrapTests(unittest.TestCase):
    def setUp(self):
        self.idx = boot_indices(1000, n_boot=500, seed=1)

    def test_shape_and_range(self):
        self.assertEqual(self.idx.shape, (500, 1000))
        self.assertTrue(self.idx.min() >= 0 and self.idx.max() < 1000)

    def test_interval_covers_the_mean_and_is_narrower_with_more_images(self):
        rng = np.random.default_rng(0)
        small = (rng.random(200) < 0.8).astype(float)
        large = (rng.random(4000) < 0.8).astype(float)
        a, lo_a, hi_a = accuracy_ci(small, boot_indices(200, 500, 0))
        b, lo_b, hi_b = accuracy_ci(large, boot_indices(4000, 500, 0))
        self.assertTrue(lo_a <= a <= hi_a and lo_b <= b <= hi_b)
        self.assertLess(hi_b - lo_b, hi_a - lo_a)

    def test_known_interval_width(self):
        # With accuracy p and n images, the standard error is sqrt(p(1-p)/n). The 95% interval is about 4 SE wide.
        rng = np.random.default_rng(3)
        values = (rng.random(1000) < 0.7).astype(float)
        _, lo, hi = accuracy_ci(values, self.idx)
        expected = 3.92 * np.sqrt(0.7 * 0.3 / 1000)
        self.assertAlmostEqual(hi - lo, expected, delta=0.012)

    def test_identical_models_have_zero_difference(self):
        c = (np.random.default_rng(0).random(1000) < 0.6).astype(float)
        diff, lo, hi = paired_diff_ci(c, c, self.idx)
        self.assertEqual((diff, lo, hi), (0.0, 0.0, 0.0))

    def test_clearly_better_model_has_interval_above_zero(self):
        rng = np.random.default_rng(0)
        a = (rng.random(1000) < 0.9).astype(float)
        b = (rng.random(1000) < 0.6).astype(float)
        _, lo, _ = paired_diff_ci(a, b, self.idx)
        self.assertGreater(lo, 0)


class StatisticalSignificanceTests(unittest.TestCase):
    def test_cohens_d_identical(self):
        a = np.array([1, 0, 1, 1, 0])
        self.assertEqual(cohens_d(a, a), 0.0)

    def test_cohens_d_positive_for_superior_model(self):
        a = np.array([1, 1, 1, 1, 1, 0, 1, 1])
        b = np.array([0, 1, 0, 0, 1, 0, 0, 1])
        d = cohens_d(a, b)
        self.assertGreater(d, 0.8)  # Large effect size

    def test_mcnemar_identical(self):
        a = np.array([1, 0, 1, 1, 0, 1])
        chi2, p_val, b01, b10 = mcnemar_test(a, a)
        self.assertEqual(chi2, 0.0)
        self.assertEqual(p_val, 1.0)
        self.assertEqual(b01, 0)
        self.assertEqual(b10, 0)

    def test_mcnemar_discordant(self):
        # Model A gets 30 right that B got wrong; B gets 5 right that A got wrong
        a = np.array([1] * 30 + [0] * 5 + [1] * 50)
        b = np.array([0] * 30 + [1] * 5 + [1] * 50)
        chi2, p_val, b01, b10 = mcnemar_test(a, b)
        self.assertEqual(b10, 30)
        self.assertEqual(b01, 5)
        self.assertGreater(chi2, 10.0)
        self.assertLess(p_val, 0.001)


class PerClassTests(unittest.TestCase):
    def test_per_class_mean(self):
        values = np.array([1, 0, 1, 1, 0, 0])
        labels = np.array([0, 0, 1, 1, 2, 2])
        self.assertEqual(per_class_mean(values, labels, 3).tolist(), [0.5, 1.0, 0.0])


if __name__ == "__main__":
    unittest.main()
