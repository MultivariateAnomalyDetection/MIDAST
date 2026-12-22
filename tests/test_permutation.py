"""Regression tests for local block permutation scores and upper-tail p-values."""

import unittest
from itertools import combinations

import numpy as np

from src._ks_permutation import ks2d_scores
from src.block_permutation import BlockPermutation
from src.multivariate_statistical_test_method import ChangeDetector
from topotest import TopoTestTwosample
from utils.ndtest import avgmaxdist


def custom(score):
    # The outer test must use the statistic even if the original p-value is zero.
    return ChangeDetector("custom", custom_test=lambda x, y: (0.0, score(x, y)))


class BlockPermutationTests(unittest.TestCase):
    def test_exact_signed_and_tied_upper_tails(self):
        x, y = np.array([[3], [4]]), np.array([[1], [2]])
        # All six directed differences of sums are 4, -2, 0, 0, 2, -4.
        for transform, count in ((float, 1), (abs, 2), (lambda value: 4, 6)):
            with self.subTest(extreme=count):
                detector = custom(lambda a, b: transform(a.sum() - b.sum()))
                result = BlockPermutation(detector, m=2, block_size=1).test(x, y)
                self.assertTrue(result.exact)
                self.assertEqual(result.allocations, 6)
                self.assertEqual(result.statistic, 4)
                self.assertEqual(result.pvalue, count / 6)

    def test_monte_carlo_includes_observed_and_reproduces_draws(self):
        x, y = np.arange(4, 8)[:, None], np.arange(4)[:, None]

        def run(seed):
            draws = []

            def score(a, b):
                draws.append(tuple(a[:, 0]))
                return a.sum() - b.sum()

            test = BlockPermutation(custom(score), 4, 1, permutation_mode="monte_carlo",
                                    n_permutations=31, rng=seed)
            return test.test(x, y), draws

        result, draws = run(47)
        self.assertEqual((result, draws), run(47))
        self.assertNotEqual(draws, run(28)[1])
        self.assertFalse(result.exact)
        self.assertEqual(result.allocations, 32)
        self.assertEqual(len(draws), 32)
        self.assertEqual(draws[0], (4, 5, 6, 7))
        # Only the observed set attains this maximum, including any repeats.
        repeats = sum(set(row) == {4, 5, 6, 7} for row in draws[1:])
        self.assertEqual(result.pvalue, (1 + repeats) / 32)

    def test_whole_blocks_keep_rows_and_features_and_skip_gaps(self):
        index = np.arange(12)
        data = np.column_stack((index, index + 100))
        expected = {(0, 1), (3, 4), (6, 7), (9, 10)}
        seen = []

        def score(a, b):
            groups = []
            for sample in (a, b):
                self.assertEqual(sample.shape, (4, 2))
                np.testing.assert_array_equal(sample[:, 1], sample[:, 0] + 100)
                groups.append(frozenset(map(tuple, sample[:, 0].reshape(2, 2))))
            self.assertEqual(groups[0] | groups[1], expected)
            seen.append(groups[0])
            return a[:, 0].sum()

        test = BlockPermutation(custom(score), m=6, block_size=2, block_gap=1)
        result = test.test(data[:6], data[6:])
        self.assertEqual(result.statistic, 0 + 1 + 3 + 4)
        self.assertCountEqual(seen, [frozenset(pair) for pair in combinations(expected, 2)])
        self.assertEqual(test.observed(data[:6], data[6:]), result.statistic)

    def test_rejects_invalid_slots_and_nonfinite_scores(self):
        detector = custom(lambda a, b: np.nan)
        for m, size, gap in ((4, 0, 0), (4, 2, -1), (5, 2, 0), (6, 2, 2), (4, 3, 1)):
            with self.subTest(m=m, size=size, gap=gap), self.assertRaises(ValueError):
                BlockPermutation(detector, m, size, gap)
        x = np.arange(4)[:, None]
        with self.assertRaises(ValueError):
            BlockPermutation(detector, 4, 2).test(x, x)


class BuiltinScoreTests(unittest.TestCase):
    def test_batched_ks_matches_ndtest_including_axis_ties_and_duplicates(self):
        rng = np.random.default_rng(2026)
        masks = np.array([[i in group for i in range(6)] for group in combinations(range(6), 3)])
        # Enumerate all 20 ways to split six two-row blocks, including complements.
        masks = np.repeat(masks, 2, axis=1)
        for points in (rng.normal(size=(12, 2)), rng.integers(0, 3, size=(12, 2)), np.zeros((12, 2))):
            with self.subTest(distinct=len(np.unique(points, axis=0))):
                scores = np.array([avgmaxdist(*points[g].T, *points[~g].T) for g in masks])
                np.testing.assert_array_equal(ks2d_scores(points, masks), scores)
                order = rng.permutation(len(points))
                np.testing.assert_array_equal(ks2d_scores(points[order], masks[:, order]), scores)
                test = BlockPermutation(ChangeDetector("KSTest"), m=6, block_size=2)
                result = test.test(points[:6], points[6:])
                self.assertTrue(result.exact)
                self.assertEqual(result.allocations, 10)
                self.assertEqual(result.statistic, scores[0])
                # With six observations per group, all scores are multiples of 1/12.
                ranks = np.rint(scores * 12)
                self.assertEqual(result.pvalue, np.mean(ranks >= ranks[0]))

    def test_topology_rebuilds_grid_for_each_allocation(self):
        # A frozen observed grid changes the upper-tail count for all three curves.
        rng = np.random.default_rng(1)
        points = rng.normal(size=(16, 2))
        for curve in ("ecc", "betti", "betti_fast"):
            with self.subTest(curve=curve):
                options = dict(curve_type=curve, n_interpolation_points=13)
                scores = []
                for chosen in combinations(range(4), 2):
                    mask = np.repeat(np.isin(np.arange(4), chosen), 4)
                    reference = TopoTestTwosample(points[mask], points[~mask], loops=1, rng=rng, **options)
                    scores.append(reference.observed_distance)
                test = BlockPermutation(ChangeDetector("TopologyTest"), m=8, block_size=4, **options)
                result = test.test(points[:8], points[8:])
                self.assertTrue(result.exact)
                self.assertEqual(result.allocations, 3)
                self.assertEqual(result.statistic, scores[0])
                self.assertEqual(result.pvalue, sum(s >= scores[0] for s in scores) / 6)


if __name__ == "__main__":
    unittest.main()
