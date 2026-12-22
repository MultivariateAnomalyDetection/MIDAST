"""Data for the three manuscript examples, using zero-based row indices.

The CSV and VARMAX simulator come from the supplied repository. The sinusoid
is reconstructed because data/simulations/gen_data.py was omitted. The saved
softwarex_examples.ipynb plot and metadata use six cycles per segment, while
the current code and the article both specify twelve. We follow the latter.
Using six cycles as a cross-check, the grid and RNG convention below reproduced
both stored traces visually. The original arrays were unavailable for an exact
comparison. No detector output was used to select the generation parameters.
"""

from pathlib import Path

import numpy as np
import pandas as pd

_ROOT = Path(__file__).resolve().parents[1]


def _correlation():
    # Allow imports from the project root and from the notebook's MIDAST path.
    try:
        from MIDAST.src.varmax_simulations import varmax_simulations
    except ModuleNotFoundError as exc:
        if exc.name != "MIDAST":
            raise
        from src.varmax_simulations import varmax_simulations

    before = varmax_simulations(N=500, d=2, n_star=500, sigma=np.eye(2), seed=202609)
    after = varmax_simulations(
        N=500, d=2, n_star=500, sigma=np.array([[1.0, 0.5], [0.5, 1.0]]), seed=202610
    )
    return np.vstack((before, after))


def _sinusoid():
    """Assume a [0, 1) time grid per segment and one continuous RNG stream."""
    rng = np.random.default_rng(20260908)
    t = np.arange(500)[:, None] / 500
    segments = []
    for phase in ([0.0, 0.0], [0.0, np.pi / 2]):
        signal = [1.0, 0.8] * np.sin(2 * np.pi * 12 * t + phase)
        noise = rng.normal(scale=[0.35, 0.2], size=signal.shape)
        segments.append(signal + noise)
    return np.vstack(segments)


def load_case(name: str) -> tuple[np.ndarray, np.ndarray | None]:
    """Return observation rows and matching seconds for 'motor', else None for time."""
    if name == "motor":
        raw = pd.read_csv(_ROOT / "real_data" / "measurement_05.csv").iloc[:, :4]
        raw.columns = ["time_s", "gforce_x", "gforce_y", "gforce_z"]
        data = raw.loc[raw["time_s"].between(50.0, 150.0)].reset_index(drop=True)
        return data.iloc[:, 1:].to_numpy(), data["time_s"].to_numpy()
    if name == "corr":
        return _correlation(), None
    if name == "sine":
        return _sinusoid(), None
    raise ValueError(f"Unknown case {name!r}. Expected 'motor', 'corr', or 'sine'.")
