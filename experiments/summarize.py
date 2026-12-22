"""Recompute all summary tables from paired trial logs and article case files."""
import csv, json
from pathlib import Path
from itertools import groupby
import numpy as np
root=Path(__file__).parent/'results'
def read(path):
    return json.loads((root/path).read_text(encoding="utf-8"))

def save(name,rows):
    with (root/name).open("w",newline="",encoding="utf-8") as out:
        writer=csv.DictWriter(out,fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)

def summarize():
    old, new = read('topo_null_original.json'), read('topo_null.json')
    assert len(old)==len(new)
    for a,b in zip(old,new):
        assert a['seed']==b['seed']
        np.testing.assert_allclose(a['t'],b['t'],atol=1e-14)
    null=[]
    for typ,records in [('original',old),('corrected',new)]:
        hit=sum(q['t'][0]>q['theta'] if typ=='original' else q['p'][0]<=.1 for q in records)
        alarm=sum(bool(q['cp']) for q in records)
        null.append(dict(method='TopologyTest',version=typ,n=len(records),hit=hit,alarm=alarm))
    save('null_summary.csv', null)
    rows=[]
    for fname in ('paired.json','strong.json'):
        data=read(fname)
        for group in data['summary']:
            matches=[row for row in data[group['version']] if row['method']==group['method'] and row['rho']==group['rho']]
            runs=[max((len(list(g)) for h,g in groupby(row['hit']) if h),default=0) for row in matches]
            rr={f'r{i}':sum(run>=i for run in runs) for i in range(1,6)}
            assert rr['r5']==group['alarm']
            rows.append({**group,**rr})
    save('power_summary.csv',rows)
    cases=[]
    for path in sorted((root/'corrected').glob('*.json')):
        prev,now=read('original/'+path.name),read('corrected/'+path.name)
        cases.append(dict(case=now['case'],method=now['method'],mode=now['mode'],
                          before=prev['cp'],after=now['cp'],before_alarm=prev['alarms'],
                          after_alarm=now['alarms'],new_s=now.get('cp_s',[]),new_alarm_s=now.get('alarms_s',[])))
    save('cases.csv',cases)
    return null,rows,cases

if __name__=='__main__':
    for table in summarize():
        for row in table:
            print(*row.values())
