"""Reproduce the first-opportunity null benchmark with the unmodified public fit API."""
from pathlib import Path
import sys,os, json, time, argparse
from multiprocessing import Pool
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"MIDAST"), str(root/"topotests")]
import numpy as np
from src.multivariate_statistical_test_method import OnlineChangeDetector

def run(k):
    x = np.random.default_rng(20261220+k).standard_normal((800,3))
    d = OnlineChangeDetector("TopologyTest",bn=100)
    cp = d.fit(x, window_size=200, shift=100, alpha=.10, persistence_r=3,
               curve_type="betti_fast", block_size=40, permutation_mode="exact")
    return dict(seed=20261220+k, cp=cp, p=[v['pvalue'] for v in d.scan_results_],
                t=[v['statistic'] for v in d.scan_results_])

if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("--jobs",type=int,default=3)
    parser.add_argument("--n",type=int,default=100)
    args=parser.parse_args()
    start=time.perf_counter()
    res=[]
    with Pool(args.jobs) as pool:
        for i,v in enumerate(pool.imap(run, range(args.n))):
            res.append(v)
            if (i+1)%10==0:
                print(i+1, sum(row['p'][0]<=.1 for row in res), sum(bool(row['cp']) for row in res), round(time.perf_counter()-start,1), flush=True)
    target=root/'experiments/results'
    target.mkdir(parents=True,exist_ok=True)
    (target/'topo_null.json').write_text(json.dumps(res,indent=2))
