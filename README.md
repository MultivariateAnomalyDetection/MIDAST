# MIDAST | Local block permutations

This research copy contains the updated detectors and a reproducible comparison with the supplied initial_repo.zip. The updated case notebook is **MIDAST_article.ipynb**. The pre-existing notebooks and original README in historical/ document previous experiments. Their paths, saved outputs and parameters can differ from the current manuscript.

## Applying only the source and tests

The detector and tests are already updated in this directory. To update a separate, unchanged extraction of the original archive, run the following from the root of that other extraction. The patch excludes notebooks, data, logs and experiment scripts.

    git apply --check /path/to/MIDAST_permutations.patch
    git apply /path/to/MIDAST_permutations.patch

Use the commands below for local execution. The original pyproject.toml targets unrelated wheel directories and is retained for comparison. It is not the installation route for these experiments.

## Quick start

From the directory containing this file, in Python 3.12:

    python -m pip install -r requirements-audit.txt
    export PYTHONPATH="$PWD/MIDAST:$PWD/topotests"
    python -m unittest discover -s tests -v
    python experiments/corrected.py --cases corr sine
    python experiments/corrected.py --cases motor --jobs 2

The CSV summary and detailed JSON records are already in experiments/results. Exact permutations in three dimensions can take several minutes. Use the local copies of both MIDAST and topotests. R is optional and was not used for these experiments.

## Local decision

    from src.multivariate_statistical_test_method import OnlineChangeDetector
    from experiments.article_data import load_case
    x, time_s = load_case("motor")
    detector = OnlineChangeDetector("TopologyTest")
    change_points = detector.fit(x, window_size=200, shift=100, alpha=0.10,
        persistence_r=3, curve_type="betti_fast", block_size=40,
        permutation_mode="exact")
    print(change_points, detector.alarm_indices, detector.alarms_)

For each pair of windows, retain the first block_size observations of every slot of length block_size + block_gap. Both windows must contain the same integer number K of complete slots. The optional block_gap counts omitted sampled observations per slot, including at the end of each window. Assign the pooled 2K blocks to two groups of K, retaining the coordinate vectors and within-block order. Recompute the same raw statistic on each resulting pair, including its interpolation grid for TopologyTest. This uses full regrouped samples rather than averages of per-block Betti curves.

The exact p-value is the fraction of allocations with a statistic at least as large as observed. The KS statistic in two dimensions and the topological distance are symmetric. Evaluating one representative per complementary pair gives 126 distinct unordered allocations when K=5. The custom and other paths enumerate both directions. Ties are included, allowing 1e-12 relative rounding error. Monte Carlo uses the original split and B independent uniformly shuffled balanced masks, with p=(1 + number at least as extreme)/(B+1). Every reassignment uses each retained observation once. An observation can occur again in another replicate.

- Online uses block_size=1 by default, which permutes individual vectors. Pass an explicit block_size for temporal block permutations. All principal article runs use five blocks per window, length 40 for the motorbike or 20 for the simulations. This is an experimental choice. Select a layout before testing.
- Offline use ChangeDetector(..., mode="enhanced").fit(..., block_size=..., permutation_mode="exact"). Without block_size the original test-specific p-value path remains available, including the historic two-sided topological test. The separate offline calibrate() method now uses disjoint, geometry-matched reference pairs. It cannot be combined with the local permutation path. Its empirical p-value can be no smaller than 1/(number of reference pairs + 1).
- auto enumerates up to 512 allocations, then switches to Monte Carlo. exact has a 100,000-allocation safety limit. monte_carlo takes n_permutations, falling back to loops or bn. Pass rng as a seed or NumPy generator. In exact mode these counts and seeds do not affect results. n_jobs is available for exact offline runs.
- The statistic should be deterministic, large for discrepancies, and invariant to within-group ordering of the whole blocks. A custom test returns (pvalue, statistic). Its internal p-value is ignored when the outer permutation test supplies the p-value. Only the two-dimensional KS and TopologyTest paths have optimized score evaluation.
- Block exchangeability under the null is needed for finite-sample permutation validity. Autocorrelation can invalidate this assumption. Enumeration alone does not establish it. The threshold alpha is local. No full-stream false-alarm guarantee is claimed.

## Online clock and offline indexing

Online scans start at boundary 2m, as in the original code, to isolate calibration effects. Use first_boundary=m for the earliest feasible comparison. A boundary j uses [j-m,j) and [j,j+m). Consecutive p-values at most alpha count as hits. Alarm row j+m-1 is the last required observation, without CPU latency. fast takes the maximum of the last up to three hits. accurate searches every admissible boundary within m of the first hit using only data through the alarm row. Both return the earliest maximum on exact ties. A new cycle waits for two fresh windows after the last alarm. This can miss nearby changes. Use store_trace=False to avoid storing per-scan diagnostic records. The API takes a complete array but every decision uses only its observed prefix.

Offline includes the last full pair, records the actual span with exclusive right end and, for a positive inter-window gap, uses the floor of the midpoint between inner endpoints. Otherwise it uses the start of the right window. The persistence filter uses <= alpha. Group representatives use the lower middle of the tied maximizing positions. The previous index-median implementation could return a non-maximizing point.

## Reproducing the comparisons

Use the trusted original archive as the argument to baseline scripts. These load the original detector in a separate process. Re-running overwrites the corresponding result files. Commands below assume initial_repo.zip is one directory above this extracted folder.

    python experiments/original.py ../initial_repo.zip --jobs 2
    python experiments/corrected.py --jobs 2
    python experiments/corrected.py --cases corr sine --individual
    python experiments/motor_r2.py
    python experiments/topo_null_original.py ../initial_repo.zip
    python experiments/topo_null.py --jobs 3
    python experiments/paired.py ../initial_repo.zip --jobs 2
    python experiments/paired.py ../initial_repo.zip --jobs 2 --rho 0.9 --out experiments/results/strong.json
    python experiments/summarize.py

The manuscript determines the window settings, thresholds and data generation parameters. The block configuration and the seed used to reproduce the original topological permutations are choices for this audit. The original source includes no gen_data.py. We reconstruct the sinusoid using 12 cycles per segment, index j/500, Gaussian noise and a shared generator seeded with 20260908. The old plot contains six cycles. Exact identity with the authors' missing generator cannot be guaranteed. The original online decision uses only observed_distance. For repeated controls loops=1 saves time without changing that score. The full article examples use the original counts of 100 or 50 and seed 20261220. Changes to implementation details between releases may alter results. Times in JSON are diagnostics under concurrent workloads and must not be used for a speed claim.
