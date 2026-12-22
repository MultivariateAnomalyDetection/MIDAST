"""Observed TopoTest distances for the outer permutation test."""
import numpy as np
from topotest.betti_curve import compute_betti_curve
from topotest.ecc import compute_ecc


def topology_score(left, right, *, curve_type="ecc", norm="sup",
                   n_interpolation_points=2000, max_homology_dim=1,
                   loops=None, rng=None, verbose=False):
    """Match TopoTestTwosample.observed_distance without inner permutations.

    Rebuild the grid for each allocation. The grid endpoint depends on both
    samples, so freezing the original endpoint would treat the observed
    allocation differently from the others. Each cloud is processed once.
    The resampling options are accepted for compatibility and have no effect.
    """
    if curve_type not in ("ecc", "betti", "betti_fast"):
        raise ValueError(f"Unknown curve_type: {curve_type}")
    if norm not in ("sup", "l1", "l2"):
        raise ValueError(f"Unknown norm: {norm}")
    if n_interpolation_points < 2:
        raise ValueError("n_interpolation_points must be at least 2")
    if max_homology_dim < 0:
        raise ValueError("max_homology_dim must be nonnegative")

    def curves(points):
        if curve_type == "ecc":
            ecc = compute_ecc(np.asarray(points))
            return ecc[:, 0], [ecc[:, 1]]
        kind = "alpha_fast" if curve_type == "betti_fast" else "alpha"
        return compute_betti_curve(np.asarray(points), max_homology_dim, kind)

    fx, cx = curves(left)
    fy, cy = curves(right)
    endpoint = max(fx[-1], fy[-1])
    grid = np.linspace(0, endpoint, n_interpolation_points)
    # Right-continuous step functions, equivalent to interp1d(kind="previous").
    ix = np.searchsorted(fx, grid, side="right") - 1
    iy = np.searchsorted(fy, grid, side="right") - 1
    total = 0.0
    for a, b in zip(cx, cy):
        diff = a[ix] - b[iy]
        if curve_type == "ecc":
            # The bundled TopoTest appends (endpoint, 0) to both ECCs.
            diff[grid == endpoint] = 0.0
        if norm == "sup":
            total += float(np.max(np.abs(diff)))
        else:
            integrate = np.trapezoid if hasattr(np, "trapezoid") else np.trapz
            total += float(integrate(np.abs(diff) if norm == "l1" else diff**2, x=grid))
    return total
