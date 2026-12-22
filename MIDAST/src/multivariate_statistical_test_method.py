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
        if self.mode == "legacy":
            raise ValueError(
                "Calibration is only available in enhanced mode. "
                "Use mode='enhanced' in constructor."
            )

        n_rows = df.shape[0]
        q = intra_window_step

        # Extract all possible windows from calibration data
        window_span = (window_size - 1) * q + 1
        n_windows = (n_rows - window_span) // (window_span // 2) + 1

        if n_windows < 2:
            raise ValueError("Calibration data too short. Need at least 2 windows.")

        # Extract windows
        windows = []
        for i in range(n_windows):
            start = i * (window_span // 2)
            if start + window_span <= n_rows:
                windows.append(self._extract_window(df, start, window_size, q))

        # Compute pairwise distances
        distances = []
        n_pairs = 0
        max_pairs = n_calibration_pairs if n_calibration_pairs else len(windows) * (len(windows) - 1) // 2

        for i in range(len(windows)):
            for j in range(i + 1, len(windows)):
                if n_pairs >= max_pairs:
                    break
                result = self._compute_test(windows[i], windows[j], **kwargs)
                distances.append(result[1])  # Store statistic/distance
                n_pairs += 1
            if n_pairs >= max_pairs:
                break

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

        n_rows, dimension = df.shape
        q = intra_window_step

        # Compute iteration range based on window parameters
        if q == 1 and gap == 0:
            # Legacy formula
            max_start = n_rows - 2 * window_size
        else:
            # Enhanced formula
            max_start = self._compute_max_index(n_rows, window_size, q, gap)

        if max_start <= 0:
            raise ValueError(
                f"Data too short for given parameters. Need at least "
                f"{2 * (window_size - 1) * q + gap + 2} rows, got {n_rows}."
            )

        for ind in trange(0, max_start, shift):
            # Extract windows
            if q == 1 and gap == 0:
                # Legacy: consecutive windows
                values1 = df[ind : ind + window_size, :]
                values2 = df[ind + window_size : ind + 2 * window_size, :]
                position = int(ind + window_size)
            else:
                # Enhanced: sparse sampling with gap
                values1 = self._extract_window(df, ind, window_size, q)
                window2_start_idx = ind + (window_size - 1) * q + 1 + gap
                values2 = self._extract_window(df, window2_start_idx, window_size, q)
                window1_end = ind + (window_size - 1) * q
                position = int((window1_end + window2_start_idx) // 2)

            # Compute test
            result = self._compute_test(values1, values2, **kwargs)

            # Store results
            results_statistic[position] = result[1]

            # Compute p-value (empirical or from test)
            if use_empirical_pvalue and self.calibrated:
                results_pvalue[position] = self.compute_empirical_pvalue(result[1])
            else:
                results_pvalue[position] = result[0]

        results_df = pd.DataFrame()
        results_df["id"] = list(results_statistic.keys())
        results_df["id"] = results_df["id"].astype(int)
        results_df["window1_start"] = [el - window_size for el in results_statistic.keys()]
        results_df["window2_end"] = [el + window_size for el in results_statistic.keys()]
        results_df["statistic"] = list(results_statistic.values())
        results_df["pvalue"] = list(results_pvalue.values())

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
        # Apply persistence rule if r > 1 (enhanced mode only)
        if persistence_r > 1 and self.mode == "enhanced":
            results_df = self._apply_persistence_rule(results_df.copy(), alpha, persistence_r)

        if max_pvalues_for_grouping:
            change_points = (
                results_df[results_df.pvalue <= alpha]
                .sort_values(by="pvalue")
                .reset_index(drop=True)
                .loc[:max_pvalues_for_grouping, :]
                .sort_values(by="id")
                .reset_index(drop=True)
            )
        else:
            change_points = results_df[results_df.pvalue <= alpha]

        if not change_points.empty:
            change_points["group"] = None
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

            if based_on == "pvalue":
                cp_values = results_df.groupby(by="group")["pvalue"].min().reset_index().values
                cp_id = []
                for item in cp_values:
                    group_name, pmin = item
                    cp_id.append(
                        int(np.round(
                            np.median(results_df[(results_df.group == group_name) & (results_df.pvalue == pmin)].index)
                        ))
                    )
            elif based_on == "statistic":
                cp_values = results_df.groupby(by="group")["statistic"].max().reset_index().values
                cp_id = []
                for item in cp_values:
                    group_name, stat_max = item
                    cp_id.append(
                        int(np.round(
                            np.median(
                                results_df[(results_df.group == group_name) & (results_df.statistic == stat_max)].index
                            )
                        ))
                    )

            else:
                raise ValueError("Parameter 'based_on' should be 'statistic' or 'pvalue'.")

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
        (including j) where pvalue < alpha.

        Args:
            results_df: DataFrame with test results.
            alpha: Significance level.
            persistence_r: Minimum consecutive rejections required.

        Returns:
            Filtered DataFrame with only persistent detections.
        """
        if len(results_df) < persistence_r:
            return results_df

        # Create binary rejection indicator
        rejections = (results_df["pvalue"] < alpha).values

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
    """
    Online sequential change detector with adaptive threshold recalibration
    (mode='enhanced_faster').

    Phase 0  – Calibrate θ from the first 2·window_size stable observations.
    Phase 1  – Scan sequentially; if T > θ for persistence_r consecutive
               windows → CP detected.
    Phase 2  – Locate CP:
                 fast     = argmax T among the (up to) last 3 hit positions.
                 accurate = dense scan in [first_hit−m, first_hit+m].
    After CP – Collect 2·window_size new observations, re-estimate θ, repeat.

    Note: calibration with exactly 2·m points yields one (w1, w2) pair;
    passing a larger stable prefix improves the threshold estimate.
    """

    def __init__(
        self,
        test_name: str = "KSTest",
        bn: int = 200,
        custom_test: Callable | None = None,
    ) -> None:
        super().__init__(
            test_name=test_name,
            bn=bn,
            mode="enhanced_faster",
            custom_test=custom_test,
        )
        self.threshold: float | None = None
        self.detected_change_points: list[int] = []

    # ==================== CALIBRATION ====================

    def _estimate_threshold(
        self,
        data: np.ndarray,
        window_size: int,
        alpha: float,
        shift: int = 1,
        **kwargs,
    ) -> float:
        """(1-α) quantile of H₀ statistic from consecutive non-overlapping window pairs."""
        statistics = []
        for i in range(0, len(data) - 2 * window_size + 1, shift):
            w1 = data[i : i + window_size]
            w2 = data[i + window_size : i + 2 * window_size]
            statistics.append(self._compute_test(w1, w2, **kwargs)[1])
        if not statistics:
            raise ValueError(
                f"Calibration segment too short: need >= {2 * window_size} rows, "
                f"got {len(data)}."
            )
        return float(np.quantile(statistics, 1.0 - alpha))

    # ==================== CP LOCATION ====================

    def _locate_cp(
        self,
        fast_or_accurate: str,
        first_hit_pos: int,
        hit_records: dict,
        data: np.ndarray,
        window_size: int,
        **kwargs,
    ) -> int:
        """
        fast:     argmax T among the (up to) last 3 hit positions.
        accurate: dense scan in [first_hit−m, first_hit+m], return argmax T.
        """
        if fast_or_accurate == "fast":
            candidates = sorted(hit_records.items())[-3:]
            return int(max(candidates, key=lambda x: x[1])[0])

        seg_start = max(0, first_hit_pos - window_size)
        seg_end = min(len(data), first_hit_pos + window_size)
        best_stat, best_pos = -np.inf, first_hit_pos
        for i in range(seg_start, seg_end - 2 * window_size + 1):
            stat = self._compute_test(
                data[i : i + window_size],
                data[i + window_size : i + 2 * window_size],
                **kwargs,
            )[1]
            if stat > best_stat:
                best_stat, best_pos = stat, i + window_size
        return int(best_pos)

    # ==================== MAIN LOOP ====================

    def fit(  # type: ignore[override]
        self,
        df,
        window_size: int,
        shift: int = 10,
        alpha: float = 0.05,
        persistence_r: int = 3,
        fast_or_accurate: str = "fast",
        **kwargs,
    ) -> list[int]:
        """
        Online CP detection: calibrate → scan → locate → recalibrate → repeat.
        Returns list of detected CP positions (indices into the original series).
        """
        data = df.values if isinstance(df, pd.DataFrame) else np.asarray(df)
        n, calib_size = len(data), 2 * window_size
        self.window_size = window_size

        if n < calib_size + window_size:
            raise ValueError(
                f"Data too short: need >= {calib_size + window_size} rows."
            )

        # Phase 0: initial calibration on first 2m stable points
        theta = self._estimate_threshold(
            data[:calib_size], window_size, alpha, shift, **kwargs
        )

        change_points: list[int] = []
        hits, first_hit_pos = 0, None
        hit_records: dict[int, float] = {}
        ind = calib_size  # w1=[ind-m, ind), w2=[ind, ind+m), position=ind

        while ind + window_size <= n:
            stat = self._compute_test(
                data[ind - window_size : ind],
                data[ind : ind + window_size],
                **kwargs,
            )[1]

            if stat > theta:
                if first_hit_pos is None:
                    first_hit_pos = ind
                hits += 1
                hit_records[ind] = stat

                if hits >= persistence_r:
                    cp = self._locate_cp(
                        fast_or_accurate, first_hit_pos, hit_records,
                        data, window_size, **kwargs,
                    )
                    change_points.append(cp)

                    recalib_end = cp + calib_size
                    hits, first_hit_pos, hit_records = 0, None, {}

                    if recalib_end + window_size > n:
                        break

                    # Recalibrate on 2m observations right after the detected CP
                    theta = self._estimate_threshold(
                        data[cp : recalib_end], window_size, alpha, shift, **kwargs
                    )
                    ind = recalib_end
                    continue
            else:
                hits, first_hit_pos, hit_records = 0, None, {}

            ind += shift

        self.detected_change_points = change_points
        return change_points
