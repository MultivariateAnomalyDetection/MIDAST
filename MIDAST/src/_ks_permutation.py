"""Batch evaluation of the two-dimensional KS statistic in utils.ndtest."""

import numpy as np


def ks2d_scores(pooled: np.ndarray, masks: np.ndarray) -> np.ndarray:
    """Return one avgmaxdist score per balanced partition of the pooled points.

    The rows of `pooled` are 2m points in two dimensions. Each boolean row
    of `masks` selects m points for the first sample and its complement for
    the second. The order of the points within either sample is irrelevant.
    """
    pooled = np.asarray(pooled)
    masks = np.asarray(masks)
    if pooled.ndim != 2 or pooled.shape[1] != 2 or not len(pooled) or len(pooled) % 2:
        raise ValueError("pooled must have shape (2m, 2) with m positive")
    n = len(pooled)
    m = n // 2
    if masks.ndim != 2 or masks.shape[1] != n or masks.dtype != np.bool_:
        raise ValueError("masks must be a boolean array of shape (n_partitions, 2m)")
    if np.any(masks.sum(axis=1) != m):
        raise ValueError("each mask must select exactly half of the pooled points")

    x, y = pooled.T
    # Counts of ones are exact in float32 through 2**24. Use float64 for
    # all proportions to preserve the original statistic's rounding.
    count_dtype = np.float32 if n <= 2**24 else np.float64
    weights = masks.astype(count_dtype)
    first = np.zeros(len(masks))
    second = np.zeros(len(masks))
    # Limit temporary storage for quadrant indicators and partition counts.
    block_size = max(1, 1_000_000 // (n + len(masks)))
    for start in range(0, n, block_size):
        anchors = slice(start, start + block_size)
        # As in quadct, points tied on an axis belong to its <= side.
        left = x[:, None] <= x[anchors]
        below = y[:, None] <= y[anchors]
        quadrants = np.stack((left & below, left & ~below, ~left & below)).astype(count_dtype)
        # Sum over points for every partition and anchor without dispatching
        # small matrix products to a multithreaded BLAS on every window.
        counts = np.einsum("pi,qia->qpa", weights, quadrants).astype(float, copy=False)
        a1, b1, c1 = counts / m
        a2, b2, c2 = (quadrants.sum(axis=1, keepdims=True) - counts) / m
        # Keep quadct's arithmetic order so floating-point ties agree as well.
        d1 = 1 - a1 - b1 - c1
        d2 = 1 - a2 - b2 - c2

        # maxdist takes the anchor's own group first and reassigns just
        # the anchor, even when several points share its coordinates.
        selected = masks[:, anchors]
        sign = np.where(selected, 1.0, -1.0)
        low = high = sign * (a1 - a2) - 1 / m
        for delta in (b1 - b2, c1 - c2, d1 - d2):
            oriented = sign * delta
            low = np.minimum(low, oriented)
            high = np.maximum(high, oriented)
        scores = np.maximum(-low, high + 1 / m)
        first = np.maximum(first, np.where(selected, scores, 0).max(axis=1))
        second = np.maximum(second, np.where(selected, 0, scores).max(axis=1))

    return (first + second) / 2
