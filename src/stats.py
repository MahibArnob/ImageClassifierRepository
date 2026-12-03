"""Bootstrap helpers and statistical significance tests (numpy and python math only).

The same resampled image indices are reused for every model and every condition.
That makes all comparisons paired for free: two models are always judged on the same
resampled test sets.
"""
import math
import numpy as np


def boot_indices(n, n_boot=2000, seed=0):
    """Draw `n_boot` resamples of `n` images (with replacement). Shape: (n_boot, n)."""
    rng = np.random.default_rng(seed)
    return rng.integers(0, n, size=(n_boot, n), dtype=np.int32)


def boot_means(values, idx):
    """Mean of `values` on every resample. Shape: (n_boot,)."""
    return np.asarray(values, dtype=float)[idx].mean(axis=1)


def percentile_ci(samples, level=0.95):
    """Middle `level` share of the samples, as (low, high)."""
    tail = (1.0 - level) / 2.0 * 100.0
    lo, hi = np.percentile(samples, [tail, 100.0 - tail])
    return float(lo), float(hi)


def accuracy_ci(correct, idx, level=0.95):
    """Accuracy and its bootstrap interval. `correct` holds one 0/1 (or 0..1) value per image."""
    correct = np.asarray(correct, dtype=float)
    lo, hi = percentile_ci(boot_means(correct, idx), level)
    return float(correct.mean()), lo, hi


def paired_diff_ci(correct_a, correct_b, idx, level=0.95):
    """Mean difference (a - b) per image, with a bootstrap interval. Both are scored on the same images."""
    diff = np.asarray(correct_a, dtype=float) - np.asarray(correct_b, dtype=float)
    return accuracy_ci(diff, idx, level)


def per_class_mean(values, labels, n_classes):
    """Average of `values` inside each class. Shape: (n_classes,)."""
    values = np.asarray(values, dtype=float)
    labels = np.asarray(labels)
    return np.array([values[labels == c].mean() for c in range(n_classes)])


def cohens_d(correct_a, correct_b):
    """Cohen's d effect size for paired binary outcomes (a - b)."""
    diff = np.asarray(correct_a, dtype=float) - np.asarray(correct_b, dtype=float)
    std = float(diff.std(ddof=1))
    if std < 1e-12:
        return 0.0
    return float(diff.mean() / std)


def mcnemar_test(correct_a, correct_b):
    """McNemar's test with continuity correction for paired classifiers.

    Tests null hypothesis of equal marginal probabilities of error.
    Returns (chi2_statistic, p_value, b01, b10) where:
      b01 = A incorrect, B correct
      b10 = A correct, B incorrect
    """
    a = np.asarray(correct_a, dtype=bool)
    b = np.asarray(correct_b, dtype=bool)
    b01 = int(np.sum(~a & b))
    b10 = int(np.sum(a & ~b))
    n_discordant = b01 + b10
    if n_discordant == 0:
        return 0.0, 1.0, 0, 0
    chi2 = float((abs(b10 - b01) - 1.0) ** 2 / n_discordant)
    # Exact p-value for 1 degree of freedom: erfc(sqrt(chi2 / 2))
    p_value = float(math.erfc(math.sqrt(chi2 / 2.0)))
    return chi2, p_value, b01, b10
