"""Sampling primitives shared by receiver and landmark beliefs."""

import numpy as np


def systematic(weights, rng, count=None):
    """Pick ancestor indices in the untouched posterior population."""
    cdf = np.cumsum(weights)
    cdf[-1] = 1.0
    count = len(weights) if count is None else count
    positions = (rng.random() + np.arange(count)) / count
    return np.searchsorted(cdf, positions, side="right")
