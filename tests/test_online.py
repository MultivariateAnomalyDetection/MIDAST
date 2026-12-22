"""Integration tests for the local test, persistence, and detection clock."""
import unittest

import numpy as np

from src.multivariate_statistical_test_method import ChangeDetector, OnlineChangeDetector


def distance(left, right):
    # The deliberately uninformative p-value must be replaced by local inference.
    return 1.0, abs(left.mean() - right.mean())


def online():
    return OnlineChangeDetector("custom", custom_test=distance)


class TestOnline(unittest.TestCase):
    def test_alpha_changes_decision_for_the_same_local_partition(self):
        # Five blocks per group. Four zero blocks are concentrated in one
        # group. The two tails together contain 2*6 of 252 assignments.
        x = np.repeat([0]*4 + [1]*6, 2)
        d = online()
        opts = dict(window_size=10, first_boundary=10, block_size=2,
                    persistence_r=1, permutation_mode="exact")
        self.assertEqual(d.fit(x, alpha=0.05, **opts), [10])
        self.assertEqual(d.alarm_indices, [19])
        self.assertAlmostEqual(d.scan_results_[0]["pvalue"], 12/252)
        self.assertEqual(d.fit(x, alpha=0.02, **opts), [])
        self.assertEqual(d.alarms_, [])
        self.assertEqual(d.alarm_indices, [])
        self.assertEqual(len(d.scan_results_), 1)

    def test_dense_localisation_uses_only_available_data(self):
        # The true boundary 13 lies strictly between the two grid hits.
        x = np.r_[np.zeros(13), np.ones(7)]
        opts = dict(window_size=6, shift=2, alpha=0.05, persistence_r=2,
                    permutation_mode="exact")
        d = online()
        self.assertEqual(d.fit(x, **opts), [12])
        self.assertEqual(d.alarm_indices, [19])
        self.assertEqual(d.alarms_[0]["hit_positions"], [12, 14])
        self.assertEqual(d.fit(x[:-1], fast_or_accurate="accurate", **opts), [])
        # With one more observation all needed windows are now complete.
        # Appending a future suffix may not change this first decision.
        for data in (x, np.r_[x, [99.0]*6]):
            self.assertEqual(d.fit(data, fast_or_accurate="accurate", **opts), [13])
            self.assertEqual(d.alarm_indices, [19])
            self.assertEqual(d.refinement_positions_, [list(range(6, 15))])
            self.assertEqual([s["last"] for s in d.scan_results_], [17, 19])

    def test_restart_requires_two_fresh_windows(self):
        x = np.repeat([0, 1, 1, 0], 5)
        d = online()
        opts = dict(window_size=5, first_boundary=5, shift=1, persistence_r=1,
                    fast_or_accurate="accurate")
        self.assertEqual(d.fit(x[:-1], **opts), [5])
        self.assertEqual(d.fit(x, **opts), [5, 15])
        self.assertEqual(d.alarm_indices, [9, 19])
        self.assertEqual([s["boundary"] for s in d.scan_results_], [5, 15])
        self.assertEqual(d.refinement_positions_, [[5], [15]])

    def test_miss_breaks_the_run(self):
        # Four disjoint pairs, with a non-significant second pair.
        x = np.repeat([0, 1, 1, 1, 1, 0, 0, 1], 4)
        d = online()
        d.fit(x, window_size=4, first_boundary=4, shift=8, persistence_r=2)
        self.assertEqual([r["hit"] for r in d.scan_results_], [True, False, True, True])
        self.assertEqual(d.alarm_indices, [31])
        self.assertEqual(d.alarms_[0]["hit_positions"], [20, 28])

    def test_invalid_parameters(self):
        for bad in (dict(shift=0), dict(persistence_r=0), dict(first_boundary=4),
                    dict(first_boundary=16), dict(fast_or_accurate="unknown"),
                    dict(alpha=0), dict(alpha=1), dict(alpha=np.nan),
                    dict(block_size=5), dict(block_size=2)):
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                online().fit(np.arange(20), window_size=5, **bad)


class TestOfflineLocal(unittest.TestCase):
    def test_sparse_pair_and_gap_with_exact_cutoff(self):
        # Only one full pair fits. Contrast selected rows with the skipped ones.
        x = np.full(20, 1000.0)
        x[0:9:2] = 0
        x[11:20:2] = 1
        d = ChangeDetector("custom", mode="enhanced", custom_test=distance)
        table = d.fit(x, window_size=5, intra_window_step=2, gap=2,
                      block_size=1, permutation_mode="exact")
        self.assertEqual(len(table), 1)
        row = table.iloc[0]
        self.assertEqual((row.id, row.window1_start, row.window2_end), (9, 0, 20))
        self.assertEqual(row.statistic, 1)
        self.assertAlmostEqual(row.pvalue, 2/252)
        self.assertIsNone(d.analyze_results(table, persistence_r=2, alpha=0.05))

    def test_online_and_offline_local_pvalues_agree(self):
        data = np.arange(32)
        opts = dict(window_size=8, block_size=2, permutation_mode="exact", shift=4)
        d = ChangeDetector("custom", mode="enhanced", custom_test=distance)
        table = d.fit(data, **opts)
        other = online()
        other.fit(data, first_boundary=8, persistence_r=6, **opts)
        self.assertEqual(table.id.tolist(), [8, 12, 16, 20, 24])
        np.testing.assert_array_equal(table.pvalue, [r["pvalue"] for r in other.scan_results_])
        # Comparison is inclusive in both the significance and persistence filters.
        self.assertEqual(len(d._apply_persistence_rule(table, table.pvalue.iloc[0], 5)), 5)


if __name__ == "__main__":
    unittest.main()
