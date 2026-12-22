from typing import Union

import numpy as np


def varmax_simulations(
    N: int,
    d: int,
    n_star: int,
    AR_params: Union[np.ndarray, None] = None,
    MA_params: Union[np.ndarray, None] = None,
    sigma: Union[np.ndarray, None] = None,
    mean_shift: Union[float, np.ndarray] = 0,
    seed: Union[int, None] = None,
) -> np.ndarray:
    """
    Simulate a d-dimensional VARMAX(p, q) series of length N with a mean shift at n_star.

    Model (for t = 0, ..., N-1):
        Y_t = A_1 Y_{t-1} + ... + A_p Y_{t-p}
            + eps_t
            + M_1 eps_{t-1} + ... + M_q eps_{t-q}
            + mean_shift * 1{t >= n_star}

    where eps_t ~ N(0, sigma).

    Args:
        N:           Total number of observations.
        d:           Dimensionality of the series.
        n_star:      Change-point index (0-based). Mean shift is added from this
                     observation onward.
        AR_params:   AR coefficient matrices, shape (p, d, d) or (d, d) for p=1.
                     None means no AR component.
        MA_params:   MA coefficient matrices, shape (q, d, d) or (d, d) for q=1.
                     None means no MA component.
        sigma:       Innovation covariance matrix, shape (d, d).
                     None defaults to identity.
        mean_shift:  Scalar or array of length d added to Y_t for t >= n_star.
                     Default is 0 (no shift).
        seed:        Random seed for reproducibility.

    Returns:
        np.ndarray of shape (N, d).

    Examples:
        # VAR(1) with mean shift of 2 at observation 500
        A = 0.5 * np.eye(3)
        data = varmax_simulations(N=1000, d=3, n_star=500, AR_params=A, mean_shift=2)

        # VARMA(1,1), 2-dimensional, shift vector [1, -1]
        A = np.array([[0.4, 0.1], [0.0, 0.3]])
        M = np.array([[0.2, 0.0], [0.0, 0.2]])
        data = varmax_simulations(N=1000, d=2, n_star=500, AR_params=A, MA_params=M,
                                  mean_shift=np.array([1.0, -1.0]))
    """
    if not (0 <= n_star <= N):
        raise ValueError(f"n_star must be in [0, N], got n_star={n_star}, N={N}.")

    rng = np.random.default_rng(seed)

    if sigma is None:
        sigma = np.eye(d)
    sigma = np.asarray(sigma, dtype=float)

    # Normalise AR/MA params to shape (order, d, d)
    def _to_3d(params, name):
        arr = np.asarray(params, dtype=float)
        if arr.ndim == 2:
            arr = arr[np.newaxis]
        if arr.ndim != 3 or arr.shape[1] != d or arr.shape[2] != d:
            raise ValueError(
                f"{name} must have shape (order, {d}, {d}) or ({d}, {d}), "
                f"got {arr.shape}."
            )
        return arr

    AR = _to_3d(AR_params, "AR_params") if AR_params is not None else np.empty((0, d, d))
    MA = _to_3d(MA_params, "MA_params") if MA_params is not None else np.empty((0, d, d))

    p, q = len(AR), len(MA)
    shift = np.broadcast_to(np.atleast_1d(np.asarray(mean_shift, dtype=float)), (d,)).copy()

    # Burn-in to remove initialisation artefacts
    burn_in = max(p, q, 1) * 10
    total = N + burn_in

    eps = rng.multivariate_normal(np.zeros(d), sigma, size=total)
    Y = np.zeros((total, d))

    lag = max(p, q, 1)  # safe indexing offset

    for t in range(lag, total):
        Y[t] = eps[t].copy()
        for i, A in enumerate(AR):
            Y[t] += A @ Y[t - i - 1]
        for j, M in enumerate(MA):
            Y[t] += M @ eps[t - j - 1]
        # Index in the final output after discarding burn-in
        if (t - burn_in) >= n_star:
            Y[t] += shift

    return Y[burn_in:]
