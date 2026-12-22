"""Exploratory sensitivity check, holding all parameters except r fixed."""
from pathlib import Path
import sys, json
from article_data import load_case
root=Path(__file__).resolve().parents[1]
sys.path[:0] = [str(root/"MIDAST"), str(root/"topotests")]
from src.multivariate_statistical_test_method import OnlineChangeDetector

if __name__=="__main__":
    x,ts=load_case("motor")
    d=OnlineChangeDetector("TopologyTest")
    params=dict(window_size=200,shift=100,alpha=.1,persistence_r=2,
                curve_type='betti_fast',block_size=40,permutation_mode='exact')
    cps=d.fit(x,**params)
    res=dict(cp=cps,alarms=d.alarm_indices,cp_s=ts[cps].tolist(),
             alarms_s=ts[d.alarm_indices].tolist(),settings=params,
             trace=d.scan_results_)
    print(cps,res['cp_s'],res['alarms_s'],flush=True)
    (root/'experiments/results/motor_r2.json').write_text(json.dumps(res,indent=2))
