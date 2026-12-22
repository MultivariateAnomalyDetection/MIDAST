"""Run the manuscript series with local block permutations, in both modes."""
from pathlib import Path
import sys, time, json, argparse
root = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"MIDAST"), str(root/"topotests")]
from article_data import load_case
from original import SETTINGS, SEED
from src.multivariate_statistical_test_method import ChangeDetector, OnlineChangeDetector


def run(case, method, mode, jobs=1, individual=False):
    x, t = load_case(case)
    m, shift, alpha, r, loops = SETTINGS[case]
    q,gap = (2,10) if case=='motor' and mode=='offline' else (1,0)
    opts = dict(block_size=1 if individual else m//5, rng=SEED,
                permutation_mode="monte_carlo" if individual else "exact")
    if individual:
        opts['n_permutations']=199
    if method=='TopologyTest':
        opts['curve_type']='betti_fast'
    start = time.perf_counter()
    if mode=='online':
        d = OnlineChangeDetector(method)
        cp = d.fit(x,m,shift,alpha,r,**opts)
        trace = d.scan_results_
        alarms = d.alarm_indices
    else:
        d=ChangeDetector(method,mode='enhanced')
        df=d.fit(x,m,shift,intra_window_step=q,gap=gap,n_jobs=jobs,**opts)
        cp=d.analyze_results(df,alpha=alpha,persistence_r=r,
                             max_no_changes=1 if case=='motor' else None)
        trace=df.to_dict("records")
        alarms=[]
    elapsed=time.perf_counter()-start
    cp=[] if cp is None else list(map(int,cp))
    info=dict(case=case,method=method,mode=mode,cp=cp,alarms=alarms,elapsed_s=elapsed,
              settings=dict(window_size=m,shift=shift,alpha=alpha,persistence_r=r,
                            intra_window_step=q,gap=gap,**opts), trace=trace)
    if t is not None:
        info.update(cp_s=[float(t[i]) for i in cp],alarms_s=[float(t[i]) for i in alarms])
    target=root/'experiments/results'/('individual' if individual else 'corrected')
    target.mkdir(exist_ok=True,parents=True)
    (target/f'{case}_{method}_{mode}.json').write_text(json.dumps(info,indent=2,allow_nan=False))
    print(case,method,mode,cp,alarms,round(elapsed,2),flush=True)

if __name__=="__main__":
    p=argparse.ArgumentParser()
    p.add_argument('--cases',nargs='+',default=list(SETTINGS),choices=list(SETTINGS))
    p.add_argument('--modes',nargs='+',default=['offline','online'],choices=['offline','online'])
    p.add_argument('--jobs',type=int,default=1,help='parallel workers for exact offline scan')
    p.add_argument('--individual',action='store_true',help='additional point permutation diagnostic')
    args=p.parse_args()
    for case in args.cases:
        for method in (['TopologyTest'] if case=='motor' else ['KSTest','TopologyTest']):
            for mode in args.modes:
                run(case,method,mode,1 if args.individual else args.jobs,args.individual)
