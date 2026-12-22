# topotest_in_midast

This repository integrates topological data analysis (TDA) tools from the `topotests` library into the MIDAST change-point detection framework.

---

## Installation

The repository supports Python 3.10–3.12. From the repository root, create and
activate the virtual environment, then install the project and the dependencies
used by MIDAST and the benchmark notebooks:

```bash
uv venv --python 3.12 .venv
source .venv/bin/activate

uv pip install -e . -e topotests \
  -r MIDAST/requirements.txt \
  -r topotests/requirements.txt \
  -r data/real/human_activity_segmentation_challenge/requirements.txt \
  -r data/real/time-series-segmentation-benchmark/requirements.txt
```

The benchmark requirements use `aeon>=1.7.0`. The older `aeon==0.1.0rc0`
requires `numpy<1.25` and is incompatible with the current project
dependencies. The R-backed MIDAST tests additionally require R; without R,
`rpy2` can be installed in ABI mode with `RPY2_CFFI_MODE=ABI`, but R-backed
tests will remain unavailable.

Check the installation with:

```bash
python -m pip check
```

---

## Notebook: `Test_single_traj.ipynb`

The notebook demonstrates end-to-end change-point detection on a single simulated trajectory. Below are the key functions and classes used.

---

### Data generation

#### `SubGaussianTrajectory`
*Module: `MIDAST/src/sub_gaussian_simulations.py`*

Generates bivariate sub-Gaussian trajectories with a structural break in the correlation structure.

```python
instance = SubGaussianTrajectory()
instance.set_setup(setup)
df = instance.single_trial(experiment_id="1", n=1000, n_star=300, save_dir="NEW")
```

| Parameter | Description |
|-----------|-------------|
| `setup` | Dict keyed by `experiment_id`. Each entry contains `alpha1`, `alpha2` (stability indices), `rho_before`, `rho_after` (correlations). |
| `n` | Total number of observations. |
| `n_star` | Change-point index — correlation changes at this position. |
| `save_dir` | Directory where the CSV is saved. |

Returns a `pd.DataFrame` with columns `x` and `y`.

---

#### `varmax_simulations`
*Module: `MIDAST/src/varmax_simulations.py`*

Simulates a *d*-dimensional VARMAX(*p*, *q*) series with an optional mean shift at a given index.

```python
df2 = varmax_simulations(
    N=1000, d=2, n_star=500,
    AR_params=np.array([[0.5, 0.1], [0.2, 0.3]]),
    mean_shift=np.array([0, 1]),
    seed=42,
)
```

| Parameter | Description |
|-----------|-------------|
| `N` | Total number of observations. |
| `d` | Dimensionality of the series. |
| `n_star` | Change-point index (0-based); mean shift is applied from this point onward. |
| `AR_params` | AR coefficient matrices, shape `(p, d, d)` or `(d, d)` for *p* = 1. `None` = no AR component. |
| `MA_params` | MA coefficient matrices, shape `(q, d, d)` or `(d, d)` for *q* = 1. `None` = no MA component. |
| `sigma` | Innovation covariance `(d, d)`. `None` defaults to identity. |
| `mean_shift` | Scalar or array of length *d* added for *t* ≥ `n_star`. |
| `seed` | Random seed. |

Returns `np.ndarray` of shape `(N, d)`.

---

### Topological curves

#### `compute_betti_curve_alpha`
*Module: `topotests/topotest/betti_curve.py`*

Computes Betti curves (β₀ and β₁ as functions of the filtration radius) using an **Alpha Complex**.

```python
filtration_values, betti_curves = compute_betti_curve_alpha(points, max_homology_dim=1)
```

- `filtration_values` — sorted filtration parameter values at which Betti numbers change.
- `betti_curves` — list of arrays, one per homology dimension.

#### `compute_betti_curve_alpha_fast`
*Module: `topotests/topotest/betti_curve.py`*

Faster variant of `compute_betti_curve_alpha` producing identical results. Recommended when computing many curves inside a sliding window.

```python
filt, curves = compute_betti_curve_alpha_fast(points)
```

---

### Change-point detection

#### `ChangeDetector`
*Module: `MIDAST/src/multivariate_statistical_test_method.py`*

Sliding-window change-point detector. Applies a two-sample statistical test between adjacent windows and accumulates evidence of a structural break.

```python
detector = ChangeDetector(test_name="TopologyTest", mode="enhanced")

results_df = detector.fit(
    df=data,
    window_size=200,
    shift=10,
    curve_type="betti_fast",   # or "ecc"
    intra_window_step=2,       # q
    gap=10,                    # ℓ
)

results = detector.analyze_results(
    results_df=results_df,
    alpha=0.05,
    max_no_changes=1,
    persistence_r=3,
)
```

**Constructor parameters**

| Parameter | Description |
|-----------|-------------|
| `test_name` | Two-sample test: `"KSTest"`, `"TopologyTest"`, `"MMDTest"`, `"KernelDensitiesTest"`, `"CramerTest"`, `"CopulaTest"`, or `"custom"`. |
| `mode` | `"legacy"` (default) — backward-compatible; `"enhanced"` — sparse sampling and gap support; `"enhanced_faster"` — delegates to `OnlineChangeDetector`. |

**`fit()` parameters**

| Parameter | Description |
|-----------|-------------|
| `df` | Input data as `np.ndarray` or `pd.DataFrame`. |
| `window_size` | Size *m* of each comparison window. |
| `shift` | Step Δ between consecutive window positions. |
| `intra_window_step` | *q* — sparse sampling step within a window (enhanced only, default 1). |
| `gap` | *ℓ* — gap between the two compared windows (enhanced only, default 0). |
| `use_empirical_pvalue` | Use calibrated empirical p-values instead of asymptotic ones. |
| `curve_type` | Topological summary for `TopologyTest`: `"ecc"` or `"betti_fast"`. |

**`analyze_results()` parameters**

| Parameter | Description |
|-----------|-------------|
| `results_df` | DataFrame returned by `fit()`. |
| `alpha` | Significance level. |
| `max_no_changes` | Maximum number of change points to report. |
| `persistence_r` | *r* — require *r* consecutive rejections before declaring a change point (reduces false positives). |

Returns a list of detected change-point indices.

To use a user-defined two-sample test, set `test_name="custom"` and pass a
callable as `custom_test` when constructing the detector. The callable must
accept `(values1, values2, **kwargs)` and return `(pvalue, statistic)`.
Keyword arguments supplied to `fit()`, `calibrate()`, or online `fit()` are
forwarded to it. A mapping with `pvalue` and `statistic` keys, or an object
with matching attributes, is also accepted.

---

#### `OnlineChangeDetector`
*Module: `MIDAST/src/multivariate_statistical_test_method.py`*

Used internally when `mode="enhanced_faster"`. Provides a faster online scan that trades off some flexibility for speed.

```python
results = change_point_detection(
    df=df.values,
    method="TopologyTest",
    n_bkps=1,
    window_size=200,
    shift=10,
    alpha=0.05,
    mode="enhanced_faster",
    persistence_r=3,
    fast_or_accurate="accurate",
)
```

| Parameter | Description |
|-----------|-------------|
| `persistence_r` | Consecutive rejections required. |
| `fast_or_accurate` | `"fast"` — quick CP location heuristic; `"accurate"` — refined CP location. |

---

#### `change_point_detection` (notebook helper)
*Defined in `Test_single_traj.ipynb`*

Convenience wrapper around `ChangeDetector` and `OnlineChangeDetector` that dispatches to the correct backend based on `method` and `mode`.

```python
results = change_point_detection(
    df=df.values,
    method="KSTest",       # or "TopologyTest", "MMDTest", etc.
    n_bkps=1,
    window_size=200,
    shift=10,
    alpha=0.05,
    mode="enhanced",       # "legacy", "enhanced", "enhanced_faster"
    intra_window_step=2,
    gap=10,
    persistence_r=3,
)
```

Returns a list of detected change-point indices (empty list if none detected).

---

### Configuration

Global constants defined in the notebook control all experiments:

| Constant | Default | Description |
|----------|---------|-------------|
| `WINDOW_SIZE` | 200 | Sliding window size *m*. |
| `N_BKPS` | 1 | Expected number of change points. |
| `ALPHA` | 0.05 | Significance level. |
| `N_LIST` | `[1000]` | Trajectory lengths to test. |
| `MODE` | `"enhanced"` | Detection mode. |
| `INTRA_WINDOW_STEP` | 2 | Sparse sampling step *q* (enhanced mode). |
| `GAP` | 10 | Gap *ℓ* between windows (enhanced mode). |
| `PERSISTENCE_R` | 3 | Required consecutive rejections *r*. |
| `CALIBRATION_DATA` | `None` | Optional stable-regime data for empirical p-value calibration. |
