"""Upper-tail permutation inference for a single pair of MIDAST windows."""
from dataclasses import dataclass
from itertools import combinations
from math import comb
from numbers import Integral

import numpy as np
from ._ks_permutation import ks2d_scores
from ._topology_score import topology_score


@dataclass(frozen=True)
class LocalResult:
    pvalue: float
    statistic: float
    allocations: int
    exact: bool


def positive_int(value, name):
    if isinstance(value, bool) or not isinstance(value, Integral) or value < 1:
        raise ValueError(f"{name} must be a positive integer")
    return int(value)


class BlockPermutation:
    """Permutation of whole temporal blocks between two equally sized groups.

    For exact inference use every balanced allocation. Complementary allocations
    are identical for the two symmetric built-in scores, so evaluate just one
    representative. For random inference add the observed allocation explicitly.
    A valid exact test requires exchangeable blocks under H0 and a fixed score
    invariant to the order of whole blocks within each group. This condition
    also applies to custom tests and to their preprocessing steps.
    """
    def __init__(self, detector, m, block_size, block_gap=0, *,
                 permutation_mode="auto", n_permutations=None, rng=None, **options):
        self.m = positive_int(m, "window_size")
        self.b = positive_int(block_size, "block_size")
        if not isinstance(block_gap, Integral) or block_gap < 0:
            raise ValueError("block_gap must be a nonnegative integer")
        self.gap = int(block_gap)
        self.stride = self.b + self.gap
        self.k, remainder = divmod(self.m, self.stride)
        if remainder or self.k < 2:
            raise ValueError("window_size must contain at least two complete slots "
                             "of length block_size + block_gap, with no remainder")
        if permutation_mode not in ("auto", "exact", "monte_carlo"):
            raise ValueError("permutation_mode must be auto, exact, or monte_carlo")
        self.detector = detector
        self.mode = permutation_mode
        self.rng = np.random.default_rng(rng)
        loops = options.pop("loops", None)
        if n_permutations is None:
            n_permutations = loops if loops is not None else detector.boot_num
        self.draws = positive_int(n_permutations, "n_permutations")
        self.options = options
        self.fixed = {}

    def _plan(self, dimension):
        sym = (self.detector.test_name == "TopologyTest" or
               (self.detector.test_name == "KSTest" and dimension == 2))
        n = comb(2*self.k, self.k) // (2 if sym else 1)
        exact = self.mode == "exact" or (self.mode == "auto" and n <= 512)
        if exact and n > 100_000:
            raise ValueError("Too many exact allocations. Use permutation_mode='monte_carlo'.")
        return sym, n, exact

    def _masks(self, dimension):
        k = self.k
        symmetric, total, exact = self._plan(dimension)
        if exact:
            if symmetric not in self.fixed:
                rows = np.zeros((total, 2*k), dtype=bool)
                if symmetric:
                    rows[:,0] = True
                a = int(symmetric)
                for j, chosen in enumerate(combinations(range(a, 2*k), k-a)):
                    rows[j,list(chosen)] = True
                self.fixed[symmetric] = rows
            return self.fixed[symmetric], True
        rows = np.zeros((self.draws+1, 2*k), dtype=bool)
        rows[:,:k] = True
        # Row zero is always the observed split. Random splits may repeat.
        self.rng.permuted(rows[1:], axis=1, out=rows[1:])
        return rows, False

    def pool(self, left, right):
        x, y = np.asarray(left), np.asarray(right)
        if x.ndim != 2 or x.shape != y.shape or len(x) != self.m:
            raise ValueError("Expected two windows of shape (window_size, dimension)")
        slots = np.concatenate((x,y)).reshape(2*self.k, self.stride, x.shape[1])
        kept = slots[:,:self.b,:].reshape(-1,x.shape[1])
        if not np.isfinite(kept).all():
            raise ValueError('All retained observations must be finite')
        return kept

    def _stat(self, left, right):
        if self.detector.test_name == "TopologyTest":
            return topology_score(left, right, **self.options)
        return float(self.detector._compute_test(left, right, **self.options)[1])

    def observed(self, left, right):
        z = self.pool(left, right)
        mid = len(z)//2
        return self._stat(z[:mid],z[mid:])

    def test(self, left, right):
        z = self.pool(left, right)
        blocks, exact = self._masks(z.shape[1])
        # Each row of masks assigns all vectors from one block together.
        masks = np.repeat(blocks, self.b, axis=1)
        if self.detector.test_name == "KSTest" and z.shape[1] == 2:
            scores = ks2d_scores(z, masks)
        else:
            scores = np.array([self._stat(z[g], z[~g]) for g in masks])
        if not np.isfinite(scores).all():
            raise ValueError("Permutation statistic must be finite")
        obs = float(scores[0])
        # Count ties as extreme. Avoid losing ties to floating-point rounding.
        extreme = (scores >= obs) | np.isclose(scores, obs, rtol=1e-12, atol=0.0)
        return LocalResult(float(np.mean(extreme)), obs, len(scores), exact)
