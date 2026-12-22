from dotenv import load_dotenv

load_dotenv()

import os
import sys

sys.path.append("../")
sys.path.append("../../topotest/topotest")
from typing import Callable, Union

import numpy as np
import pandas as pd
from tqdm import trange

USE_R_TEST = os.getenv("USE_R_TESTS")
if USE_R_TEST:
    from utils.multivariate_tests_from_R import CopulaTest, CramerTest, KernelDensitiesTest, MMDTest
from topotest import TopoTestTwosample

from utils.ks_2samp import ks_2samp
from utils.ndtest import ks2d2s


class ChangeDetector:
    def __init__(
        self,
        test_name: str = "KSTest",
        bn: int = 200,
        mode: str = "legacy",
        custom_test: Callable | None = None,
    ) -> None:
        """
        Initialize the ChangeDetector class.

        Args:
            test_name (str): Name of the statistical test to use. Default is "KSTest".
            bn (int): Number of bootstrap samples. Default is 200.
            mode (str): Operating mode. "legacy" for backward-compatible behavior,
                "enhanced" for new features (sparse sampling, gap, calibration).
                Default is "legacy".
            custom_test (Callable, optional): Callable used when
                ``test_name="custom"``. It must accept ``(values1, values2,
                **kwargs)`` and return ``(pvalue, statistic)``.
        """
        if mode not in ["legacy", "enhanced", "enhanced_faster"]:
            raise ValueError("mode must be 'legacy', 'enhanced', or 'enhanced_faster'")
        if test_name == "custom" and not callable(custom_test):
            raise ValueError(
                "custom_test must be callable when test_name='custom'."
            )
        self.mode = mode
        self.boot_num = bn
        self.window_size = None
        self.test_name = test_name
        self.custom_test = custom_test
        # Calibration state (enhanced mode)
        self.calibrated = False
        self.calibration_distances = None
        # Store parameters for later use
        self.intra_window_step = 1
        self.gap = 0

    # ==================== HELPER METHODS ====================

    def _extract_window(self, df: np.ndarray, start: int, window_size: int,
                        intra_window_step: int = 1) -> np.ndarray:
        """
        Extract a window from data with optional sparse sampling.

        Args:
            df: Input data array.
            start: Starting index.
            window_size: Number of points to extract.
            intra_window_step: Step between consecutive points (q parameter).
                q=1 means consecutive points (legacy), q>1 means sparse sampling.

        Returns:
            np.ndarray: Extracted window of shape (window_size, dimension).
        """
        if intra_window_step == 1:
            return df[start : start + window_size, :]
        else:
            indices = [start + k * intra_window_step for k in range(window_size)]
            return df[indices, :]

    def _compute_max_index(self, n_rows: int, window_size: int,
                           intra_window_step: int, gap: int) -> int:
        """
        Compute maximum starting index for sliding windows.

        The temporal extent of both windows is:
        - Window 1: [s, s + (m-1)*q]
        - Window 2: [s + (m-1)*q + 1 + gap, s + 2*(m-1)*q + 1 + gap]

        So we need: s + 2*(m-1)*q + 1 + gap < n_rows
        """
        return n_rows - (2 * (window_size - 1) * intra_window_step + gap + 2)

    def _compute_test(self, values1: np.ndarray, values2: np.ndarray, **kwargs):
        """
        Compute statistical test between two windows.

        Returns:
            Tuple of (p-value, statistic/distance).
        """
        if self.test_name == "custom":
            result = self.custom_test(values1, values2, **kwargs)

            if isinstance(result, dict):
                pvalue = result.get("pvalue", result.get("p_value"))
                statistic = result.get(
                    "statistic", result.get("observed_distance")
                )
            elif hasattr(result, "pvalue") and (
                hasattr(result, "statistic") or hasattr(result, "observed_distance")
            ):
                pvalue = result.pvalue
                statistic = getattr(
                    result, "statistic", getattr(result, "observed_distance", None)
                )
            else:
                try:
                    pvalue, statistic = result[0], result[1]
                except (TypeError, IndexError, KeyError) as exc:
                    raise ValueError(
                        "A custom test must return (pvalue, statistic), a mapping "
                        "with pvalue/statistic keys, or an object with pvalue and "
                        "statistic/observed_distance attributes."
                    ) from exc

            if pvalue is None or statistic is None:
                raise ValueError(
                    "A custom test result must contain both pvalue and statistic."
                )
            return [float(pvalue), float(statistic)]

        dimension = values1.shape[1]

        if (self.test_name == "KSTest") or (self.test_name == "KSTest_DKW"):
            if (dimension == 2) and (self.test_name == "KSTest"):
                x1, y1 = values1.T
                x2, y2 = values2.T
                result = ks2d2s(x1, y1, x2, y2, extra=True)
            else:
                stat, _, _, pvalue = ks_2samp(x_val=values1, y_val=values2, alpha=0.05)
                result = [pvalue, stat]
        elif self.test_name == "TopologyTest":
            res = TopoTestTwosample(X1=values1, X2=values2, **kwargs)
            result = [res.pvalue, res.observed_distance]
        elif self.test_name == "KernelDensitiesTest":
            if USE_R_TEST:
                test_instance = KernelDensitiesTest(
                    df1=pd.DataFrame(values1),
                    df2=pd.DataFrame(values2),
                )
                result = test_instance.conduct_test(boot_num=self.boot_num)
            else:
                raise ValueError(
                    "USE_R_TEST set as False. Please download and configure R-dependencies firstly."
                )
        elif self.test_name == "MMDTest":
            if USE_R_TEST:
                test_instance = MMDTest(
                    df1=pd.DataFrame(values1),
                    df2=pd.DataFrame(values2),
                )
                result = test_instance.conduct_test()
            else:
                raise ValueError(
                    "USE_R_TEST set as False. Please download and configure R-dependencies firstly."
                )
        elif self.test_name == "CramerTest":
            if USE_R_TEST:
                test_instance = CramerTest(
                    values1=values1,
                    values2=values2,
                )
                result = test_instance.conduct_test(nboot=self.boot_num, **kwargs)
            else:
                raise ValueError(
                    "USE_R_TEST set as False. Please download and configure R-dependencies firstly."
                )
        elif self.test_name == "CopulaTest":
            if USE_R_TEST:
                test_instance = CopulaTest(
                    values1=values1,
                    values2=values2,
                )
                result = test_instance.conduct_test(boot_num=self.boot_num)
            else:
                raise ValueError(
                    "USE_R_TEST set as False. Please download and configure R-dependencies firstly."
                )
        else:
            raise NotImplementedError(f"Test '{self.test_name}' not implemented.")

        return result

    # ==================== CALIBRATION METHODS ====================

    def calibrate(
        self,
        df: np.ndarray,
        window_size: int,
        n_calibration_pairs: int = None,
        intra_window_step: int = 1,
        gap: int = 0,
        **kwargs,
    ) -> None:
        """
        Calibrate the detector using a stable regime segment.

        Computes pairwise distances between windows in the calibration segment
        to establish the null distribution for empirical p-values.

        Args:
            df (np.ndarray): Calibration data assumed to be from a single stable regime.
            window_size (int): Size of each window.
            n_calibration_pairs (int): Number of window pairs to use. If None,
                uses all possible non-overlapping pairs.
            intra_window_step (int): Step between points within window (q).
            gap (int): Gap between compared windows (l).
            **kwargs: Additional arguments for the statistical test.
        """
        if self.mode != "enhanced":
            raise ValueError(
                "Calibration is only available in enhanced mode. "
                "Use mode='enhanced' in constructor."
            )

        from .block_permutation import positive_int
        m = positive_int(window_size, "window_size")
        q = positive_int(intra_window_step, "intra_window_step")
        if not isinstance(gap, (int, np.integer)) or gap < 0:
            raise ValueError("gap must be a nonnegative integer")
        if n_calibration_pairs is not None:
            positive_int(n_calibration_pairs, "n_calibration_pairs")
        x = np.asarray(df)
        if x.ndim == 1:
            x = x[:, None]
        span = (m-1)*q+1
        # Each pair has the exact geometry of a monitored pair. No row is
        # shared by distinct reference pairs. This path is offline only.
        pair_length = 2*span+gap
        distances = []
        for i in range(0,len(x)-pair_length+1,pair_length):
            w1 = self._extract_window(x,i,m,q)
            w2 = self._extract_window(x,i+span+gap,m,q)
            distances.append(self._compute_test(w1,w2,**kwargs)[1])
            if len(distances) == n_calibration_pairs:
                break
        if not distances:
            raise ValueError("Reference must contain at least one complete pair")
        self._reference_geometry = (m,q,gap)
        self.calibration_distances = np.array(distances)
        self.calibrated = True
        self.window_size = window_size

    def compute_empirical_pvalue(self, observed_distance: float) -> float:
        """
        Compute empirical p-value from calibration distribution.

        Args:
            observed_distance: The observed test statistic/distance.

        Returns:
            Empirical p-value (tail probability).
        """
        if not self.calibrated:
            raise ValueError("Detector not calibrated. Call calibrate() first.")

        B = len(self.calibration_distances)
        count = np.sum(self.calibration_distances >= observed_distance)
        return (1 + count) / (B + 1)

    # ==================== MAIN METHODS ====================

    def test_in_window(
        self,
        df: np.ndarray,
        window_size: int,
        shift: int = 10,
        intra_window_step: int = 1,
        gap: int = 0,
        use_empirical_pvalue: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Perform statistical tests on sliding windows of the input data.

        Args:
            df (np.ndarray): Input data as a NumPy array.
            window_size (int): Size of the sliding window (number of points m).
            shift (int): Step size for the sliding window (Delta). Default is 10.
            intra_window_step (int): Step between points within a window (q).
                Default is 1 (consecutive points, legacy behavior).
                If q > 1, window spans a larger temporal range with sparse sampling.
            gap (int): Gap between the two compared windows (l). Default is 0
                (adjacent windows, legacy behavior).
            use_empirical_pvalue (bool): If True and calibrated, use empirical
                p-values from calibration distribution. Default is False.
            **kwargs: Additional arguments for specific tests.

        Returns:
            pd.DataFrame: Results containing statistics and p-values for each window.
        """
        # In legacy mode, enforce q=1 and gap=0
        if self.mode == "legacy":
            if intra_window_step != 1:
                raise ValueError(
                    "intra_window_step must be 1 in legacy mode. "
                    "Use mode='enhanced' for sparse sampling."
                )
            if gap != 0:
                raise ValueError(
                    "gap must be 0 in legacy mode. Use mode='enhanced' for window gap."
                )

        results_statistic = {}
        results_pvalue = {}

        from .block_permutation import BlockPermutation, positive_int
        x = np.asarray(df)
        if x.ndim == 1:
            x = x[:, None]
        if x.ndim != 2 or not x.shape[1]:
            raise ValueError("df must be an observation matrix")
        n_rows = len(x)
        m = positive_int(window_size, "window_size")
        q = positive_int(intra_window_step, "intra_window_step")
        shift = positive_int(shift, "shift")
        if not isinstance(gap, (int, np.integer)) or gap < 0:
            raise ValueError("gap must be a nonnegative integer")
        max_start = self._compute_max_index(n_rows, m, q, gap)
        if max_start < 0:
            raise ValueError("Data too short for the specified pair of windows")
        block_size = kwargs.pop("block_size", None)
        n_jobs = positive_int(kwargs.pop("n_jobs", 1), "n_jobs")
        tester = None
        if block_size is not None:
            if use_empirical_pvalue:
                raise ValueError("Select either a local permutation test or empirical calibration")
            tester = BlockPermutation(self, m, block_size, **kwargs)
        if n_jobs > 1 and (tester is None or not tester._plan(x.shape[1])[2]):
            raise ValueError("Parallel offline scan requires exact block permutations")

        def compare(ind):
            left_last = ind + (m-1)*q
            start2 = left_last + gap + 1
            right_last = start2 + (m-1)*q
            position = start2 if gap == 0 else (left_last + start2)//2
            left = self._extract_window(x, ind, m, q)
            right = self._extract_window(x, start2, m, q)
            if tester is None:
                pvalue, stat = self._compute_test(left, right, **kwargs)
                if use_empirical_pvalue and self.calibrated:
                    pvalue = self.compute_empirical_pvalue(stat)
            else:
                result = tester.test(left,right)
                pvalue, stat = result.pvalue, result.statistic
            return position, ind, right_last + 1, stat, pvalue

        starts = range(0, max_start + 1, shift)
        if n_jobs == 1:
            rows = [compare(i) for i in starts]
        else:
            from joblib import Parallel, delayed
            rows = Parallel(n_jobs=n_jobs)(delayed(compare)(i) for i in starts)
        results_df = pd.DataFrame(rows, columns=["id","window1_start","window2_end",
                                                 "statistic","pvalue"])
        return results_df

    def fit(
        self,
        df: np.ndarray,
        window_size: int,
        shift: int = 10,
        intra_window_step: int = 1,
        gap: int = 0,
        use_empirical_pvalue: bool = False,
        **kwargs,
    ) -> pd.DataFrame:
        """
        Fit the change detection model on the input data.

        Args:
            df (np.ndarray): Input data as a NumPy array.
            window_size (int): Size of the sliding window.
            shift (int): Step size for the sliding window. Default is 10.
            intra_window_step (int): Step between points within window (q).
                Default is 1 (legacy behavior).
            gap (int): Gap between compared windows (l). Default is 0 (legacy).
            use_empirical_pvalue (bool): Use empirical p-values from calibration.
                Only available if calibrate() was called. Default is False.
            **kwargs: Additional arguments for specific tests.

        Returns:
            pd.DataFrame: Results containing statistics and p-values for each window.
        """
        if use_empirical_pvalue and self.calibrated and (window_size,intra_window_step,gap) != self._reference_geometry:
            raise ValueError("Calibration and monitoring must use the same window geometry")
        if use_empirical_pvalue and not self.calibrated:
            raise ValueError(
                "Cannot use empirical p-values without calibration. "
                "Call calibrate() first."
            )

        results_df = self.test_in_window(
            df=df,
            window_size=window_size,
            shift=shift,
            intra_window_step=intra_window_step,
            gap=gap,
            use_empirical_pvalue=use_empirical_pvalue,
            **kwargs
        )

        self.window_size = window_size
        self.intra_window_step = intra_window_step
        self.gap = gap

        self.results_df = results_df
        return results_df

    def analyze_results(
        self,
        results_df: pd.DataFrame,
        output_type: str = "np.array",
        alpha: float = 0.05,
        shift_group: int | None = None,
        max_no_changes: int | None = None,
        max_pvalues_for_grouping: int | None = None,
        based_on: str = "statistic",
        persistence_r: int = 1,
    ) -> Union[list, pd.DataFrame, None]:
        """
        Analyze the results of the statistical tests to identify change points.

        Args:
            results_df (pd.DataFrame): DataFrame containing test results.
            output_type (str): Output format, either "np.array" or "pd.DataFrame". Default is "np.array".
            alpha (float): Significance level for p-value filtering. Default is 0.05.
            shift_group (int | None): Maximum distance between change points to group them. Default is None.
            max_no_changes (int | None): Maximum number of change points to return. Default is None.
            max_pvalues_for_grouping (int | None): Maximum number of p-values to consider for grouping. Default is None.
            based_on (str): Criterion for selecting change points, either "statistic" or "pvalue". Default is "statistic".
            persistence_r (int): Minimum number of consecutive rejections required to declare
                a change point. Default is 1 (no persistence requirement, legacy behavior).
                Higher values reduce false positives by requiring sustained evidence.

        Returns:
            Union[list, pd.DataFrame, None]: Change points as a list or DataFrame, or None if no change points are found.
        """
        from .block_permutation import positive_int
        positive_int(persistence_r, "persistence_r")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between zero and one")
        # Apply persistence rule if r > 1 (enhanced mode only)
        if persistence_r > 1 and self.mode == "enhanced":
            results_df = self._apply_persistence_rule(results_df.copy(), alpha, persistence_r)

        if max_pvalues_for_grouping:
            change_points = (
                results_df[results_df.pvalue <= alpha]
                .sort_values(by="pvalue")
                .reset_index(drop=True)
                .head(max_pvalues_for_grouping)
                .sort_values(by="id")
                .reset_index(drop=True)
            )
        else:
            change_points = results_df[results_df.pvalue <= alpha]

        if not change_points.empty:
            results_df = results_df.copy().reset_index(drop=True)
            results_df["group"] = np.nan
            values = change_points.id.values

            if not shift_group:
                shift_group = self.window_size

            groups = {}
            id = 1
            el = [values[0]]
            for item in values[1:]:
                if item - el[-1] <= shift_group:
                    el.append(item)
                else:
                    groups[id] = el
                    el = [item]
                    id += 1
            groups[id] = el

            for key in groups:
                ids = results_df[results_df.id.isin(groups[key])].index
                results_df.loc[ids, "group"] = key

            if based_on not in ("statistic", "pvalue"):
                raise ValueError("Parameter based_on must be statistic or pvalue")
            cp_id = []
            for _, group in results_df.groupby("group"):
                score = group[based_on]
                best = score.min() if based_on == "pvalue" else score.max()
                ties = group.index[score == best]
                # Always select a genuinely optimal retained position.
                cp_id.append(ties[(len(ties)-1)//2])
            cp = results_df.loc[cp_id]

            if max_no_changes:
                if based_on == "pvalue":
                    cp = cp.sort_values(by="pvalue").head(max_no_changes)
                else:
                    cp = cp.sort_values(by="statistic", ascending=False).head(max_no_changes)

            if output_type == "pd.DataFrame":
                return cp

            elif output_type == "np.array":
                return cp.id.values.astype(int)
            else:
                raise (ValueError("'output_type' undefined. Please choose 'pd.DataFrame' or 'np.array'"))
        else:
            return pd.DataFrame() if output_type == "pd.DataFrame" else None

    def _apply_persistence_rule(
        self, results_df: pd.DataFrame, alpha: float, persistence_r: int
    ) -> pd.DataFrame:
        """
        Apply persistence rule: only keep detections that have r consecutive rejections.

        A detection at position j is kept only if there exist r consecutive positions
        (including j) where pvalue <= alpha.

        Args:
            results_df: DataFrame with test results.
            alpha: Significance level.
            persistence_r: Minimum consecutive rejections required.

        Returns:
            Filtered DataFrame with only persistent detections.
        """
        if len(results_df) < persistence_r:
            return results_df.iloc[:0].copy()

        # Create binary rejection indicator
        rejections = (results_df["pvalue"] <= alpha).values

        # Find runs of consecutive rejections of length >= r
        persistent_mask = np.zeros(len(rejections), dtype=bool)

        run_start = None
        run_length = 0

        for i, rejected in enumerate(rejections):
            if rejected:
                if run_start is None:
                    run_start = i
                run_length += 1
            else:
                if run_length >= persistence_r:
                    persistent_mask[run_start : run_start + run_length] = True
                run_start = None
                run_length = 0

        # Handle run at end of sequence
        if run_length >= persistence_r:
            persistent_mask[run_start : run_start + run_length] = True

        return results_df[persistent_mask].reset_index(drop=True)


class OnlineChangeDetector(ChangeDetector):
    """Causal local block permutation tests with an r-consecutive-hit alarm.

    A result at boundary j requires rows through j+m-1 inclusive. The default
    first boundary 2*m matches the previous scan grid; pass first_boundary=m
    to start as early as possible. No calibration prefix is used. A fresh
    cycle starts after the last row consumed by the previous alarm.
    """
    def __init__(self, test_name: str = "KSTest", bn: int = 200,
                 custom_test: Callable | None = None) -> None:
        super().__init__(test_name=test_name, bn=bn, mode="enhanced_faster",
                         custom_test=custom_test)
        self.threshold = None  # No global raw-statistic cutoff.
        self._reset()

    def _reset(self):
        self.detected_change_points = []
        self.alarm_indices = []
        self.alarms_ = []
        self.scan_results_ = []
        self.refinement_positions_ = []

    def fit(self, df, window_size: int, shift: int = 10, alpha: float = 0.05,
            persistence_r: int = 3, fast_or_accurate: str = "fast", *,
            block_size: int = 1, block_gap: int = 0,
            permutation_mode: str = "auto", n_permutations: int | None = None,
            rng=None, first_boundary: int | None = None, store_trace=True, **kwargs) -> list[int]:
        """Return estimated change points; alarm_indices records decision times.

        block_size=1 permutes observation vectors. For serial dependence choose
        an explicit temporal block length and validate the calibration. Each
        window is split into slots with block_size retained rows followed by
        block_gap unused rows. Local alpha does not control repeated testing.
        Pass an integer rng for reproducible random allocations. The accurate
        search is restricted to samples already observed at the alarm.
        """
        from .block_permutation import BlockPermutation, positive_int
        self._reset()
        x = np.asarray(df)
        if x.ndim == 1:
            x = x[:,None]
        if x.ndim != 2 or not x.shape[1]:
            raise ValueError("df must be an observation matrix")
        m = self.window_size = positive_int(window_size, "window_size")
        step = positive_int(shift, "shift")
        r = positive_int(persistence_r, "persistence_r")
        if not 0 < alpha < 1:
            raise ValueError("alpha must be strictly between zero and one")
        if fast_or_accurate not in ("fast","accurate"):
            raise ValueError("fast_or_accurate must be fast or accurate")
        j = 2*m if first_boundary is None else positive_int(first_boundary, "first_boundary")
        if j < m or j+m > len(x):
            raise ValueError("The first boundary must allow two complete windows")
        test = BlockPermutation(self, m, block_size, block_gap,
                                permutation_mode=permutation_mode,
                                n_permutations=n_permutations, rng=rng, **kwargs)
        self.alpha_ = float(alpha)
        _, count, exact = test._plan(x.shape[1])
        if alpha < 1.0 / (count if exact else test.draws+1):
            import warnings
            warnings.warn("The minimum attainable p-value exceeds alpha. "
                          "Increase the number of blocks or Monte Carlo draws.",
                          UserWarning, stacklevel=2)
        cycle_start = 0
        hits = []
        while j+m <= len(x):
            result = test.test(x[j-m:j],x[j:j+m])
            last = j+m-1
            hit = result.pvalue <= alpha
            if store_trace:
                self.scan_results_.append(dict(boundary=j, last=last,
                    statistic=result.statistic, pvalue=result.pvalue, hit=hit,
                    allocations=result.allocations, exact=result.exact))
            if hit:
                hits.append((j,result.statistic))
            else:
                hits.clear()
            if len(hits) < r:
                j += step
                continue
            first = hits[0][0]
            if fast_or_accurate == "fast":
                cp = max(hits[-3:], key=lambda h: h[1])[0]
            else:
                # A candidate c needs [c-m, c+m). Never look beyond last.
                lo = max(cycle_start + m, first - m)
                hi = min(j, first + m)
                positions = range(lo, hi+1)
                self.refinement_positions_.append(list(positions))
                cp = max(positions, key=lambda c: test.observed(x[c-m:c],x[c:c+m]))
            self.detected_change_points.append(cp)
            self.alarm_indices.append(last)
            self.alarms_.append(dict(location=cp, alarm_index=last,
                hit_positions=[pos for pos,_ in hits]))
            cycle_start = last + 1
            j = cycle_start + m
            hits.clear()
        return self.detected_change_points.copy()
