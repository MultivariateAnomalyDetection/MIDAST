"""Paired first-opportunity experiment, using the original and updated online fit.

Run from the updated root with python experiments/paired.py /path/to/initial_repo.zip.
The ZIP must contain the trusted original code. No reference time series are required.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import product
import inspect
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
SEED = 20261221
OPTIONS = dict(window_size=100, shift=20, alpha=.05, persistence_r=5)
SCANS = [200, 220, 240, 260, 280]


def init(root):
    sys.path[:0] = [str(root/"MIDAST"), str(root/"topotests")]
    from src.multivariate_statistical_test_method import OnlineChangeDetector
    from topotest import TopoTestTwosample
    for fn in (OnlineChangeDetector, TopoTestTwosample):
        if not Path(inspect.getfile(fn)).resolve().is_relative_to(root):
            raise RuntimeError("Incorrect code version imported")


def run(task):
    from src.multivariate_statistical_test_method import OnlineChangeDetector
    version, method, rho, index = task
    seed = SEED + index
    x = np.random.default_rng(seed).standard_normal((380, 2))
    x[240:, 1] = rho*x[240:, 0] + np.sqrt(1-rho*rho)*x[240:, 1]
    kwargs = dict(curve_type="betti_fast") if method == "TopologyTest" else {}
    if version == "original":
        class Trace(OnlineChangeDetector):
            def _compute_test(self, *args, **kw):
                p, statistic = super()._compute_test(*args, **kw)
                scores.append(float(statistic))
                return p, statistic
        scores = []
        detector = Trace(test_name=method)
        # One inner shuffle is sufficient. The original decision discards p.
        cp = detector.fit(x, **OPTIONS, **kwargs, loops=1, rng=np.random.default_rng(seed))
        assert len(scores) == 6
        threshold, scores = scores[0], scores[1:]
        hit = [v > threshold for v in scores]
    else:
        detector = OnlineChangeDetector(test_name=method)
        cp = detector.fit(x, **OPTIONS, **kwargs, block_size=20, permutation_mode="exact")
        rows = detector.scan_results_
        assert [row["boundary"] for row in rows] == SCANS
        assert all(row["exact"] and row["allocations"] == 126 for row in rows)
        scores = [float(row["statistic"]) for row in rows]
        hit = [bool(row["hit"]) for row in rows]
    assert bool(cp) == all(hit)
    return dict(method=method, rho=rho, seed=seed, scores=scores, hit=hit,
                cp=cp, alarm=bool(cp))


def trial(root, version, rhos, n, jobs):
    tasks = product([version], ["TopologyTest", "KSTest"], rhos, range(n))
    out = []
    start = perf_counter()
    with ProcessPoolExecutor(max_workers=jobs, mp_context=get_context("spawn"),
                             initializer=init, initargs=(root,)) as pool:
        for i, row in enumerate(pool.map(run, tasks), 1):
            out.append(row)
            if i % 20 == 0:
                print(version, row["method"], row["rho"], i, round(perf_counter()-start,1),
                      flush=True)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--jobs", type=int, default=2, choices=[1, 2])
    parser.add_argument("--n", type=int, default=100)
    parser.add_argument("--rho", type=float, nargs="+", default=[0., .5])
    parser.add_argument("--out", type=Path, default=ROOT/"experiments/results/paired.json")
    args = parser.parse_args()
    if args.n < 1 or any(abs(r)>=1 for r in args.rho):
        parser.error("Use positive n and correlations strictly between -1 and 1.")
    revised = trial(ROOT, "revised", args.rho, args.n, args.jobs)
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(args.archive) as source:
            for name in source.namelist():
                if name.startswith(("initial_repo/MIDAST/", "initial_repo/topotests/")) and name.endswith(".py"):
                    source.extract(name, tmp)
        old = (Path(tmp)/"initial_repo").resolve()
        original = trial(old, "original", args.rho, args.n, args.jobs)
    for a,b in zip(original, revised):
        assert (a["method"],a["rho"],a["seed"])==(b["method"],b["rho"],b["seed"])
        np.testing.assert_allclose(a["scores"],b["scores"],rtol=1e-12,atol=1e-14)
    summary = []
    for version, data in [("original",original), ("revised",revised)]:
        for method,rho in product(("TopologyTest","KSTest"),args.rho):
            rows = [r for r in data if r["method"] == method and r["rho"] == rho]
            summary.append(dict(version=version,method=method,rho=rho,n=len(rows),
                                first=sum(r["hit"][0] for r in rows),
                                middle=sum(r["hit"][2] for r in rows),
                                alarm=sum(r["alarm"] for r in rows)))
            print(summary[-1])
    payload = dict(settings={**OPTIONS,"block_size":20,"permutation_mode":"exact",
                          "boundaries":SCANS,"change":240,"length":380,
                          "first_seed":SEED,"original_loops":1,
                          "design":"Same independent Gaussian draws across versions and scenarios within a replicate. Hits at boundary 240 use two pure samples. The other four scans contain mixed samples when correlation changes. Only one alarm is possible at row 379."},
                   summary=summary,original=original,revised=revised)
    args.out.parent.mkdir(parents=True,exist_ok=True)
    args.out.write_text(json.dumps(payload,allow_nan=False,indent=2)+"\n",encoding="utf-8")


if __name__ == "__main__":
    main()
