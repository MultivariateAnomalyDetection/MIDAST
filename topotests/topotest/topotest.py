from .ecc import *
from .betti_curve import compute_betti_curve
import pandas as pd
import numpy as np
import tqdm
import scipy.interpolate as spi
from scipy._lib._bunch import _make_tuple_bunch
from dataclasses import dataclass
from typing import Callable, Optional


def sample_standarize(sample):
    return (sample - np.mean(sample, axis=0)) / np.std(sample, axis=0)


TopoTestResult = _make_tuple_bunch("TopoTestResult", ["statistic", "pvalue"])


@dataclass
class BootstrapResult:
    observed_distance: float
    bootstrap_distances: np.ndarray
    p_value_upper: float
    p_value_lower: float
    p_value_two_sided: float
    fraction_smaller: float
    fraction_larger_equal: float
    original_phi_X: np.ndarray
    original_phi_Y: np.ndarray

    @property
    def pvalue(self) -> float:
        return self.p_value_two_sided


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
) -> BootstrapResult:
    """
    Bootstrap/permutation-style pooled resampling two-sample test.

    Pools X and Y, then repeatedly splits the pool into two groups of
    the original sizes to build a null distribution of distances.
    The upper-tail p-value p = P_boot(distance >= observed) is the
    main result: small values indicate X and Y differ.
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

    phi_X = characteristic_fn(X, **characteristic_kwargs)
    phi_Y = characteristic_fn(Y, **characteristic_kwargs)
    observed_distance = distance_fn(phi_X, phi_Y, **distance_kwargs)

    bootstrap_distances = np.zeros(K)
    for k in tqdm.tqdm(range(K), disable=not verbose):
        perm = rng.permutation(total)
        phi_Xb = characteristic_fn(Z[perm[:N]], **characteristic_kwargs)
        phi_Yb = characteristic_fn(Z[perm[N:]], **characteristic_kwargs)
        bootstrap_distances[k] = distance_fn(phi_Xb, phi_Yb, **distance_kwargs)

    fraction_smaller = np.mean(bootstrap_distances < observed_distance)
    fraction_larger_equal = np.mean(bootstrap_distances >= observed_distance)
    p_value_upper = (1 + np.sum(bootstrap_distances >= observed_distance)) / (K + 1)
    p_value_lower = (1 + np.sum(bootstrap_distances <= observed_distance)) / (K + 1)
    p_value_two_sided = min(1.0, 2.0 * min(p_value_upper, p_value_lower))

    return BootstrapResult(
        observed_distance=observed_distance,
        bootstrap_distances=bootstrap_distances,
        p_value_upper=p_value_upper,
        p_value_lower=p_value_lower,
        p_value_two_sided=p_value_two_sided,
        fraction_smaller=fraction_smaller,
        fraction_larger_equal=fraction_larger_equal,
        original_phi_X=phi_X,
        original_phi_Y=phi_Y,
    )


class TopoTestOnesample:
    """
        Class to represent one-sample TopoTest

    """

    def __init__(
        self,
        n: int,
        dim: int,
        significance_level: float = 0.05,
        norm: str = "sup",
        method: str = "approximate",
        scaling: float = 1.0,
        standarize: bool = False,
    ):
        """
        :param n: sample size
        :param dim: dimension of the sample data = dimension of the null distribution
        :param significance_level: significance level
        :param norm: which norm (distance) between sample ECC and expected ECC to use.
                    Possible options are 'sup', 'l1' or 'l2'
        :param method: which method is used to construct average ECC.
                    Possible options are 'approximate' or 'exact'.
                    Option 'exact' is time and memory(!!) consuming.
        :param scaling: Should the data be scaled prior to building the ECC.
        :param standarize: Should the input data be standardised by subtracting mean and dividing by std.
        """
        self.fitted = False
        self.sample_pts_n = n
        self.dim = dim
        self.significance_level = significance_level
        self.method = method
        self.norm = norm
        self.standarize = standarize
        self.scaling = scaling

        if norm not in ["sup", "l1", "l2"]:
            raise ValueError(f"norm must be sup or l1 or l2, got {norm} instead")
        if method not in ["approximate", "exact"]:
            raise ValueError(f"method must be approximate or exact, got {method} instead")

        if method == "approximate":
            self.representation = ecc_representation(self.norm, mode="approximate")
        else:
            self.representation = ecc_representation(self.norm, mode="exact")

        # fields below are set by fit procedure()
        self.representation_distance = None
        self.representation_threshold = None
        self.representation_signature = None

    def fit(self, rv, n_signature: int = 1000, n_test: int = None):
        """
        Fitting/Training phase of the TopoTest.
        Purpose of this method is to compute the average ECC and threshold value, that is used later to decide
        whether the null hypothesis H0 should be rejected or not.

        n_signature random samples from rv are drawn to compute
        the average ECC. Later another batch of n_test samples is computed to estimate the threshold value.

        :param rv: random number generator that provides a rvs(size=) method. Most likely you would like to go with
               sth like scipy.stats.rv_continuous object e.g. scipy.stats.norm
        :param n_signature: number of random samples drawn to compute average ECC
        :param n_test: number of sample drawn to compute the threshold value. If None is passed samples drawn to compute average ECC are used.
        """
        # generate signature samples and test sample
        if n_test is not None and n_test < 2:
            n_test = None

        samples = [rv.rvs(size=self.sample_pts_n) * self.scaling for i in range(n_signature)]
        if n_test:
            samples_test = [rv.rvs(size=self.sample_pts_n) * self.scaling for i in range(n_test)]
        else:
            samples_test = None
        if self.standarize:
            samples = [sample_standarize(sample) for sample in samples]
            if n_test:
                samples_test = [sample_standarize(sample) for sample in samples_test]

        # get signatures representations of both samples
        if n_test:
            self.representation.fit(samples)
            self.representation_distance, self.representation_signature = self.representation.transform(samples_test)
        else:
            self.representation_distance, self.representation_signature = self.representation.fit_transform(samples)
        self.representation_threshold = np.quantile(self.representation_distance, 1 - self.significance_level)
        self.fitted = True

    def predict(self, samples):
        """
        :param samples: list of arrays, sample or samples for which the test is run
        :return: list of booleans (True for accept the H0, False otherwise), list of p-values
        """
        if not self.fitted:
            raise RuntimeError("Cannot run predict(). Run fit() first!")
        if not isinstance(samples, list):
            samples = [samples]

        # check if input samples are np.ndarry or pandas.core.series
        for sample in samples:
            if not isinstance(sample, (np.ndarray, pd.core.frame.DataFrame)):
                raise ValueError("All samples must be np.ndarry or pd.core.frame.DataFrame")

        # check if all samples are of proper size
        if self.dim == 1:
            samples = [sample.reshape(-1, 1) for sample in samples]

        samples = [sample * self.scaling for sample in samples]

        if self.standarize:
            samples = [sample_standarize(sample) for sample in samples]

        distance_predict, _ = self.representation.transform(samples)

        # reject_h0 = [dp > self.representation_threshold for dp in distance_predict]
        # calculate pvalues
        pvals = [np.mean(self.representation_distance > dp) for dp in distance_predict]
        if len(samples) > 1:
            return TopoTestResult(distance_predict, pvals)
        else:
            return TopoTestResult(distance_predict[0], pvals[0])


def TopoTestTwosample(
    X1,
    X2,
    norm: str = "sup",
    loops: int = 100,
    n_interpolation_points: int = 2000,
    verbose: bool = False,
    curve_type: str = "ecc",
    max_homology_dim: int = 1,
    rng=None,
) -> BootstrapResult:
    """
    Two-sample topological test based on pooled bootstrap resampling.

    Uses bootstrap_test_from_pool internally: both ECC and Betti curve
    variants reduce to choosing characteristic_fn and distance_fn.

    :param X1: first sample, shape (n, d)
    :param X2: second sample, shape (m, d)
    :param norm: distance norm between curves — 'sup', 'l1' or 'l2'
    :param loops: number of bootstrap resampling iterations (K)
    :param n_interpolation_points: interpolation grid size
    :param verbose: show tqdm progress bar
    :param curve_type: 'ecc' (Euler Characteristic Curve) or 'betti' (Betti Curve)
    :param max_homology_dim: maximum homology dimension (only for curve_type='betti')
    :param rng: numpy random Generator; created fresh if None
    :return: BootstrapResult with p-values and bootstrap distribution
    """
    if curve_type not in ["ecc", "betti", "betti_fast"]:
        raise ValueError(f"curve_type must be 'ecc', 'betti', or 'betti_fast', got {curve_type} instead")
    if norm not in ["sup", "l1", "l2"]:
        raise ValueError(f"norm must be 'sup', 'l1' or 'l2', got {norm} instead")

    if len(X1.shape) == 1:
        X1 = X1.reshape(-1, 1)
    if len(X2.shape) == 1:
        X2 = X2.reshape(-1, 1)

    # Pre-compute a shared filtration grid from both samples so every
    # bootstrap draw is interpolated on the same support.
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

    else:  # betti or betti_fast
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
                    fill_value="extrapolate", bounds_error=False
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

    char_kwargs = {"filtration_grid": filtration_grid}
    dist_kwargs = {"norm": norm, "filtration_grid": filtration_grid}
    if curve_type in ["betti", "betti_fast"]:
        char_kwargs["max_homology_dim"] = max_homology_dim
        char_kwargs["betti_complex"] = betti_complex
        dist_kwargs["n_dims"] = n_dims

    return bootstrap_test_from_pool(
        X1, X2,
        characteristic_fn=characteristic_fn,
        distance_fn=distance_fn,
        K=loops,
        rng=rng,
        characteristic_kwargs=char_kwargs,
        distance_kwargs=dist_kwargs,
        verbose=verbose,
    )
