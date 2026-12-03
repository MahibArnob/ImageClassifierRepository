"""The train / holdout split. It is fixed, so every run uses the same images."""
import numpy as np


def holdout_split(n, frac=0.1, seed=0):
    """Split `n` training images into (fit_idx, hold_idx).

    The holdout part (10% by default) is only used to pick the learning rate.
    The seed is fixed on purpose: it must not change between runs or models.
    """
    perm = np.random.default_rng(seed).permutation(n)
    k = int(round(n * frac))
    return np.sort(perm[k:]), np.sort(perm[:k])
