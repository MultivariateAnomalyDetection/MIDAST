"""Re-run the same 3D null control with the original code from the supplied archive."""
from pathlib import Path
import tempfile, argparse,json,sys
from zipfile import ZipFile
from original import _worker_init
import numpy as np

def compare(n,loops):
    from src.multivariate_statistical_test_method import OnlineChangeDetector
    class Recorder(OnlineChangeDetector):
        def _compute_test(self,*args,**kwargs):
            result=super()._compute_test(*args,**kwargs)
            self.log.append(float(result[1]))
            return result
    rows=[]
    for k in range(n):
        seed=20261220+k
        x=np.random.default_rng(seed).standard_normal((800,3))
        d=Recorder('TopologyTest',bn=100)
        d.log=[]
        cp=d.fit(x,window_size=200,shift=100,alpha=.1,persistence_r=3,
                 curve_type='betti_fast',loops=loops,rng=np.random.default_rng(8000000+k))
        assert len(d.log)==4
        rows.append(dict(seed=seed,cp=cp,theta=d.log[0],t=d.log[1:]))
    return rows

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('archive',type=Path)
    parser.add_argument('--n',type=int,default=100)
    parser.add_argument('--loops',type=int, default=1)
    args=parser.parse_args()
    with tempfile.TemporaryDirectory() as tmp:
        with ZipFile(args.archive) as source:
            for name in source.namelist():
                if name.startswith(('initial_repo/MIDAST/', 'initial_repo/topotests/')) and name.endswith('.py'):
                    source.extract(name,tmp)
        _worker_init((Path(tmp)/'initial_repo').resolve())
        rows=compare(args.n,args.loops)
    out=Path(__file__).parent/'results'
    out.mkdir(exist_ok=True)
    (out/'topo_null_original.json').write_text(json.dumps(rows,indent=2))
    print(len(rows), sum(r['t'][0]>r['theta'] for r in rows), sum(bool(r['cp']) for r in rows))
