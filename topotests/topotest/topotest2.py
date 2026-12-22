"""Two-sample TopoTest with separately computed bootstrap and test statistic.

This module is the split counterpart of ``TopoTestTwosample`` in ``topotest.py``.
Bootstrap distances under the pooled null are computed independently of the
observed statistic, then passed into the statistic function and/or into
``bootstrap_test_from_pool``.
"""

from dataclasses import dataclass
from typing import Callable, Optional, Union

import numpy as np
import scipy.interpolate as spi
import tqdm

from .betti_curve import compute_betti_curve
from .ecc import compute_ecc_contributions_alpha


@dataclass
class StatisticResult:
    """Observed two-sample distance, without a null distribution."""

    observed_distance: float
    original_phi_X: np.ndarray
    original_phi_Y: np.ndarray

    @property
    def statistic(self) -> float:
        return self.observed_distance


@dataclass
class BootstrapResult:
    """Observed statistic together with pooled-bootstrap p-values."""

    observed_distance: float
    bootstrap_distances: np.ndarray
    p_value_upper: float
    p_value_lower: float
    p_value_two_sided: float
    fraction_smaller: float
    fraction_larger_equal: float
    original_phi_X: Optional[np.ndarray] = None
    original_phi_Y: Optional[np.ndarray] = None

    @property
    def pvalue(self) -> float:
        return self.p_value_two_sided

    @property
    def statistic(self) -> float:
        return self.observed_distance


def _as_2d(sample) -> np.ndarray:
    sample = np.asarray(sample)
    if sample.ndim == 1:
        return sample.reshape(-1, 1)
    return sample


def _validate_curve_and_norm(curve_type: str, norm: str) -> None:
    if curve_type not in ["ecc", "betti", "betti_fast"]:
        raise ValueError(
            f"curve_type must be 'ecc', 'betti', or 'betti_fast', got {curve_type} instead"
        )
    if norm not in ["sup", "l1", "l2"]:
        raise ValueError(f"norm must be 'sup', 'l1' or 'l2', got {norm} instead")


def _pvalues_from_bootstrap(observed_distance: float, bootstrap_distances: np.ndarray):
    bootstrap_distances = np.asarray(bootstrap_distances, dtype=float).ravel()
    K = bootstrap_distances.size
    if K == 0:
        fraction_smaller = float("nan")
        fraction_larger_equal = float("nan")
    else:
        fraction_smaller = float(np.mean(bootstrap_distances < observed_distance))
        fraction_larger_equal = float(np.mean(bootstrap_distances >= observed_distance))
    p_value_upper = (1 + np.sum(bootstrap_distances >= observed_distance)) / (K + 1)
    p_value_lower = (1 + np.sum(bootstrap_distances <= observed_distance)) / (K + 1)
    p_value_two_sided = min(1.0, 2.0 * min(p_value_upper, p_value_lower))
    return {
        "fraction_smaller": fraction_smaller,
        "fraction_larger_equal": fraction_larger_equal,
        "p_value_upper": float(p_value_upper),
        "p_value_lower": float(p_value_lower),
        "p_value_two_sided": float(p_value_two_sided),
        "bootstrap_distances": bootstrap_distances,
    }


def combine_bootstrap_and_statistic(
    statistic: Union[StatisticResult, float],
    bootstrap_distances: np.ndarray,
) -> BootstrapResult:
    """Turn an observed distance and a precomputed null into a ``BootstrapResult``."""
    if isinstance(statistic, StatisticResult):
        observed_distance = statistic.observed_distance
        original_phi_X = statistic.original_phi_X
        original_phi_Y = statistic.original_phi_Y
    else:
        observed_distance = float(statistic)
        original_phi_X = None
        original_phi_Y = None

    pvals = _pvalues_from_bootstrap(observed_distance, bootstrap_distances)
    return BootstrapResult(
        observed_distance=observed_distance,
        original_phi_X=original_phi_X,
        original_phi_Y=original_phi_Y,
        **pvals,
    )


def compute_bootstrap_distances(
    X: np.ndarray,
    Y: np.ndarray,
    characteristic_fn: Callable,
    distance_fn: Callable,
    K: int = 200,
    rng=None,
    characteristic_kwargs: Optional[dict] = None,
    distance_kwargs: Optional[dict] = None,
    verbose: bool = False,
) -> np.ndarray:
    """Pooled permutation null of distances. Does not compute the observed statistic.

    Pools X and Y, then repeatedly splits the pool into groups of the original
    sizes and records the distance between their characteristics.
    """
    if rng is None:
        rng = np.random.default_rng()
    if characteristic_kwargs is None:
        characteristic_kwargs = {}
    if distance_kwargs is None:
        distance_kwargs = {}

    N = X.shape[0]
    M = Y.shape[0]
    Z = np.vstack([X, Y])
    total = N + M

    bootstrap_distances = np.zeros(K)
    for k in tqdm.tqdm(range(K), disable=not verbose):
        perm = rng.permutation(total)
        phi_Xb = characteristic_fn(Z[perm[:N]], **characteristic_kwargs)
        phi_Yb = characteristic_fn(Z[perm[N:]], **characteristic_kwargs)
        bootstrap_distances[k] = distance_fn(phi_Xb, phi_Yb, **distance_kwargs)
    return bootstrap_distances


def compute_test_statistic(
    X: np.ndarray,
    Y: np.ndarray,
    characteristic_fn: Callable,
    distance_fn: Callable,
    characteristic_kwargs: Optional[dict] = None,
    distance_kwargs: Optional[dict] = None,
    bootstrap_distances: Optional[np.ndarray] = None,
) -> Union[StatisticResult, BootstrapResult]:
    """Observed two-sample distance between characteristics of X and Y.

    If ``bootstrap_distances`` is passed, p-values are attached and a
    ``BootstrapResult`` is returned; otherwise a ``StatisticResult``.
    """
    if characteristic_kwargs is None:
        characteristic_kwargs = {}
    if distance_kwargs is None:
        distance_kwargs = {}

    phi_X = characteristic_fn(X, **characteristic_kwargs)
    phi_Y = characteristic_fn(Y, **characteristic_kwargs)
    observed_distance = distance_fn(phi_X, phi_Y, **distance_kwargs)
    statistic = StatisticResult(
        observed_distance=float(observed_distance),
        original_phi_X=phi_X,
        original_phi_Y=phi_Y,
    )
    if bootstrap_distances is None:
        return statistic
    return combine_bootstrap_and_statistic(statistic, bootstrap_distances)


def bootstrap_test_from_pool(
    X: np.ndarray,
    Y: np.ndarray,
    characteristic_fn: Callable,
    distance_fn: Callable,
    K: int = 200,
    rng=None,
    characteristic_kwargs: Optional[dict] = None,
    distance_kwargs: Optional[dict] = None,
    verbose: bool = False,
    bootstrap_distances: Optional[np.ndarray] = None,
) -> BootstrapResult:
    """Two-sample test from a pooled permutation null.

    ``bootstrap_distances`` may be supplied from ``compute_bootstrap_distances``.
    If omitted they are computed here with ``K`` resamples, then passed into
    ``compute_test_statistic``.
    """
    if bootstrap_distances is None:
        bootstrap_distances = compute_bootstrap_distances(
            X,
            Y,
            characteristic_fn=characteristic_fn,
            distance_fn=distance_fn,
            K=K,
            rng=rng,
            characteristic_kwargs=characteristic_kwargs,
            distance_kwargs=distance_kwargs,
            verbose=verbose,
        )
    return compute_test_statistic(
        X,
        Y,
        characteristic_fn=characteristic_fn,
        distance_fn=distance_fn,
        characteristic_kwargs=characteristic_kwargs,
        distance_kwargs=distance_kwargs,
        bootstrap_distances=bootstrap_distances,
    )


def _make_characteristic_and_distance(
    X1: np.ndarray,
    X2: np.ndarray,
    norm: str,
    n_interpolation_points: int,
    curve_type: str,
    max_homology_dim: int,
):
    """Shared filtration grid plus characteristic and distance functions."""
    _validate_curve_and_norm(curve_type, norm)
    X1 = _as_2d(X1)
    X2 = _as_2d(X2)

    if curve_type == "ecc":
        ecc1_raw = np.array(compute_ecc_contributions_alpha(X1))
        ecc2_raw = np.array(compute_ecc_contributions_alpha(X2))
        filtration_max = max(ecc1_raw[:, 0].max(), ecc2_raw[:, 0].max())
        filtration_grid = np.linspace(0, filtration_max, n_interpolation_points)

        def characteristic_fn(points, filtration_grid):
            ecc = np.array(compute_ecc_contributions_alpha(points))
            ecc[:, 1] = np.cumsum(ecc[:, 1])
            ecc = np.vstack([ecc, [filtration_grid[-1], 0]])
            interp = spi.interp1d(ecc[:, 0], ecc[:, 1], kind="previous")
            return interp(filtration_grid)

        def distance_fn(phi_X, phi_Y, norm, filtration_grid):
            diff = phi_X - phi_Y
            if norm == "sup":
                return float(np.max(np.abs(diff)))
            if norm == "l1":
                return float(np.trapz(np.abs(diff), x=filtration_grid))
            return float(np.trapz(diff ** 2, x=filtration_grid))

        char_kwargs = {"filtration_grid": filtration_grid}
        dist_kwargs = {"norm": norm, "filtration_grid": filtration_grid}
        return X1, X2, characteristic_fn, distance_fn, char_kwargs, dist_kwargs

    betti_complex = "alpha_fast" if curve_type == "betti_fast" else "alpha"
    filt1, _ = compute_betti_curve(X1, max_homology_dim=max_homology_dim, complex_type=betti_complex)
    filt2, _ = compute_betti_curve(X2, max_homology_dim=max_homology_dim, complex_type=betti_complex)
    filtration_max = max(filt1[-1], filt2[-1])
    filtration_grid = np.linspace(0, filtration_max, n_interpolation_points)
    n_dims = max_homology_dim + 1

    def characteristic_fn(points, filtration_grid, max_homology_dim, betti_complex):
        filt_vals, betti_curves = compute_betti_curve(
            points, max_homology_dim=max_homology_dim, complex_type=betti_complex
        )
        vectors = []
        for curve in betti_curves:
            interp = spi.interp1d(
                filt_vals, curve, kind="previous",
                fill_value="extrapolate", bounds_error=False,
            )
            vectors.append(interp(filtration_grid))
        return np.concatenate(vectors)

    def distance_fn(phi_X, phi_Y, norm, filtration_grid, n_dims):
        n_pts = len(filtration_grid)
        total = 0.0
        for i in range(n_dims):
            diff = phi_X[i * n_pts:(i + 1) * n_pts] - phi_Y[i * n_pts:(i + 1) * n_pts]
            if norm == "sup":
                total += float(np.max(np.abs(diff)))
            elif norm == "l1":
                total += float(np.trapz(np.abs(diff), x=filtration_grid))
            else:
                total += float(np.trapz(diff ** 2, x=filtration_grid))
        return total

    char_kwargs = {
        "filtration_grid": filtration_grid,
        "max_homology_dim": max_homology_dim,
        "betti_complex": betti_complex,
    }
    dist_kwargs = {"norm": norm, "filtration_grid": filtration_grid, "n_dims": n_dims}
    return X1, X2, characteristic_fn, distance_fn, char_kwargs, dist_kwargs


def TopoTestTwoSample(
    X1,
    X2,
    norm: str = "sup",
    loops: int = 100,
    n_interpolation_points: int = 2000,
    verbose: bool = False,
    curve_type: str = "ecc",
    max_homology_dim: int = 1,
    rng=None,
    bootstrap_distances: Optional[np.ndarray] = None,
) -> BootstrapResult:
    """Two-sample topological test based on pooled bootstrap resampling.

    Same ECC / Betti setup as ``TopoTestTwosample``, but bootstrap distances
    can be injected via ``bootstrap_distances`` instead of being recomputed.
    """
    X1, X2, characteristic_fn, distance_fn, char_kwargs, dist_kwargs = (
        _make_characteristic_and_distance(
            X1, X2, norm, n_interpolation_points, curve_type, max_homology_dim
        )
    )
    return bootstrap_test_from_pool(
        X1,
        X2,
        characteristic_fn=characteristic_fn,
        distance_fn=distance_fn,
        K=loops,
        rng=rng,
        characteristic_kwargs=char_kwargs,
        distance_kwargs=dist_kwargs,
        verbose=verbose,
        bootstrap_distances=bootstrap_distances,
    )


class TopoTestTwoSampleDivided:
    """Two-sample TopoTest with bootstrap and statistic computed separately.

    Typical calibration workflow::

        tt = TopoTestTwoSampleDivided(curve_type="betti_fast")
        boot = tt.bootstrap(X_cal1, X_cal2, loops=200)
        result = tt.statistic(X_ref, X_test, bootstrap_distances=boot)
        # result.pvalue, result.observed_distance
    """

    def __init__(
        self,
        norm: str = "sup",
        n_interpolation_points: int = 2000,
        curve_type: str = "ecc",
        max_homology_dim: int = 1,
    ):
        _validate_curve_and_norm(curve_type, norm)
        self.norm = norm
        self.n_interpolation_points = n_interpolation_points
        self.curve_type = curve_type
        self.max_homology_dim = max_homology_dim
        self.bootstrap_distances_ = None

    def _setup(self, X1, X2):
        return _make_characteristic_and_distance(
            X1,
            X2,
            self.norm,
            self.n_interpolation_points,
            self.curve_type,
            self.max_homology_dim,
        )

    def bootstrap(
        self,
        X1,
        X2,
        loops: int = 100,
        rng=None,
        verbose: bool = False,
    ) -> np.ndarray:
        """Compute and store pooled-permutation null distances for ``(X1, X2)``."""
        X1, X2, characteristic_fn, distance_fn, char_kwargs, dist_kwargs = self._setup(X1, X2)
        self.bootstrap_distances_ = compute_bootstrap_distances(
            X1,
            X2,
            characteristic_fn=characteristic_fn,
            distance_fn=distance_fn,
            K=loops,
            rng=rng,
            characteristic_kwargs=char_kwargs,
            distance_kwargs=dist_kwargs,
            verbose=verbose,
        )
        return self.bootstrap_distances_

    def statistic(
        self,
        X1,
        X2,
        bootstrap_distances: Optional[np.ndarray] = None,
    ) -> Union[StatisticResult, BootstrapResult]:
        """Observed distance for ``(X1, X2)``.

        Pass ``bootstrap_distances`` (e.g. from ``bootstrap``) to also get p-values.
        """
        X1, X2, characteristic_fn, distance_fn, char_kwargs, dist_kwargs = self._setup(X1, X2)
        return compute_test_statistic(
            X1,
            X2,
            characteristic_fn=characteristic_fn,
            distance_fn=distance_fn,
            characteristic_kwargs=char_kwargs,
            distance_kwargs=dist_kwargs,
            bootstrap_distances=bootstrap_distances,
        )

    def __call__(
        self,
        X1,
        X2,
        loops: int = 100,
        rng=None,
        verbose: bool = False,
        bootstrap_distances: Optional[np.ndarray] = None,
    ) -> BootstrapResult:
        """Full test: optional precomputed null, otherwise resample ``loops`` times."""
        return TopoTestTwoSample(
            X1,
            X2,
            norm=self.norm,
            loops=loops,
            n_interpolation_points=self.n_interpolation_points,
            verbose=verbose,
            curve_type=self.curve_type,
            max_homology_dim=self.max_homology_dim,
            rng=rng,
            bootstrap_distances=bootstrap_distances,
        )
