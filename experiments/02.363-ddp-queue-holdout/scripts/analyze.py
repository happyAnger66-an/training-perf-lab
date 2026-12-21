"""Score only frozen point predictions, without fitting on these data."""
import csv
from pathlib import Path
from runpy import run_path
from statistics import mean
import sys

ROOT=Path(__file__).resolve().parents[1]
CORE=run_path(str(ROOT.parent/'02.356-ddp-delay-window/scripts/analyze.py'))
PLAN=run_path(str(ROOT/'scripts/forecast.py'))
schedule=PLAN['schedule']


def main(dest):
    frozen=ROOT/'reports/frozen.csv'
    with frozen.open() as f:
        pred={(r['platform'],r['mode'],r['case']):r for r in csv.DictReader(f)}
    if len(pred)!=30:
        raise ValueError('incomplete frozen conditions')
    rows=CORE['replay'](ROOT,dest,363,list(PLAN['LIMITS']),PLAN['CASES'],schedule,24,True)
    scores=[]
    for r in rows:
        if r['case']=='clean':
            continue
        ref=pred[r['platform'],r['mode'],r['case']]
        value=float(ref['estimate'])
        scores.append(dict(platform=r['platform'],trial=r['trial'],mode=r['mode'],case=r['case'],
                           observed=r['delta'],forecast=value,queue=abs(r['delta']-value),
                           full=abs(r['delta']-float(ref['full'])),hidden=abs(r['delta'])))
    result=[]
    for pl in 'hp':
        for field,values in [('trial',['A','B']),('mode',PLAN['LIMITS']),('case',PLAN['CASES'][1:]),('all',['all'])]:
            for value in values:
                group=[r for r in scores if r['platform']==pl and (field=='all' or r[field]==value)]
                result.append(dict(platform=pl,field=field,value=value,n=len(group),
                                   **{k+'_mae':mean(r[k] for r in group) for k in ['queue','full','hidden']}))
    CORE['BASE']['write'](dest/'scores.csv',scores)
    CORE['BASE']['write'](dest/'paired.csv',result)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
