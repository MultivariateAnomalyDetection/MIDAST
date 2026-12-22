"""Reproduce the original detector results from a trusted copy of initial_repo.zip.

Run from the updated project root, e.g.
    python experiments/original.py /path/to/initial_repo.zip --cases corr sine --jobs 2
The archived detectors run in separate processes. The datasets and settings
match the article_data module, including its reconstruction of the sine series.
"""
import argparse
from concurrent.futures import ProcessPoolExecutor
import inspect
import json
from multiprocessing import get_context
from pathlib import Path
import sys
import tempfile
from time import perf_counter
from zipfile import ZipFile

SEED = 20261220
SETTINGS = {
    # window, step, alpha, persistence, number of topological permutations
    "motor": (200, 100, 0.1, 3, 100),
    "corr": (100, 20, 0.05, 5, 50),
    "sine": (100, 10, 0.1, 3, 50),
}


def _worker_init(root):
    sys.path[:0] = [str(root / "MIDAST"), str(root / "topotests"), str(root)]
    from src.multivariate_statistical_test_method import ChangeDetector
    from topotest import TopoTestTwosample

    for fn in (ChangeDetector, TopoTestTwosample):
        if not Path(inspect.getfile(fn)).resolve().is_relative_to(root):
            raise RuntimeError("The baseline would import a different copy of the detector.")


def _run(job):
    import numpy as np
    from src.multivariate_statistical_test_method import ChangeDetector, OnlineChangeDetector
    from article_data import load_case

    case, method, mode = job
    x, times = load_case(case)
    m, shift, alpha, r, loops = SETTINGS[case]
    q, gap = (2, 10) if case == "motor" and mode == "offline" else (1, 0)
    limit = 1 if case == "motor" and mode == "offline" else None
    opts = (dict(curve_type="betti_fast", loops=loops, rng=np.random.default_rng(SEED))
            if method == "TopologyTest" else {})
    settings = dict(window_size=m, shift=shift, alpha=alpha, persistence_r=r, bn=loops,
                    intra_window_step=q, gap=gap, max_no_changes=limit)
    if opts:
        settings.update(loops=loops, seed=SEED, curve_type="betti_fast")
    alarms = []

    class TraceOnline(OnlineChangeDetector):
        def _locate_cp(self, fast_or_accurate, first_hit_pos, hit_records,
                       data, window_size, **kwargs):
            alarms.append(int(max(hit_records) + window_size - 1))
            return super()._locate_cp(fast_or_accurate, first_hit_pos, hit_records,
                                      data, window_size, **kwargs)

    start = perf_counter()
    if mode == "offline":
        detector = ChangeDetector(test_name=method, bn=loops, mode="enhanced")
        table = detector.fit(x, window_size=m, shift=shift,
                             intra_window_step=q, gap=gap, **opts)
        points = detector.analyze_results(table.copy(), alpha=alpha, persistence_r=r,
                                          max_no_changes=limit)
    else:
        settings["fast_or_accurate"] = "fast"
        detector = TraceOnline(test_name=method, bn=loops)
        points = detector.fit(x, window_size=m, shift=shift, alpha=alpha,
                              persistence_r=r, fast_or_accurate="fast", **opts)
    elapsed = perf_counter() - start
    cp = [] if points is None else list(map(int, points))
    result = dict(case=case, method=method, mode=mode, cp=cp, alarms=alarms,
                  elapsed_s=elapsed, settings=settings)
    if mode == "offline":
        result["trace"] = table[["id", "statistic", "pvalue"]].to_dict("records")
    if times is not None:
        result["cp_s"] = [float(times[i]) for i in cp]
        result["alarms_s"] = [float(times[i]) for i in alarms]
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, help="Trusted original initial_repo.zip")
    parser.add_argument("--cases", nargs="+", choices=list(SETTINGS), default=list(SETTINGS))
    parser.add_argument("--jobs", type=int, choices=[1, 2], default=1)
    parser.add_argument("--out", type=Path,
                        default=Path(__file__).resolve().parent / "results" / "original")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    jobs = [(case, method, mode) for case in args.cases
            for method in (["TopologyTest"] if case == "motor" else ["KSTest", "TopologyTest"])
            for mode in ("offline", "online")]
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(args.archive) as source:
            for name in source.namelist():
                if name.startswith(("initial_repo/MIDAST/", "initial_repo/topotests/")) and name.endswith(".py"):
                    source.extract(name, tmp)
        root = (Path(tmp) / "initial_repo").resolve()
        with ProcessPoolExecutor(max_workers=args.jobs, mp_context=get_context("spawn"),
                                 initializer=_worker_init, initargs=(root,)) as pool:
            for job, result in zip(jobs, pool.map(_run, jobs)):
                path = args.out / ("_".join(job) + ".json")
                path.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n",
                                encoding="utf-8")
                print(*job, result["cp"], result["alarms"], round(result["elapsed_s"], 3),
                      flush=True)


if __name__ == "__main__":
    main()
