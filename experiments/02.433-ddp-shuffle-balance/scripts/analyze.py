"""Validate row assignments, event lifetimes and per-window memory counters."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.431-ddp-skew-order/scripts/analyze.py'))
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate')
       for mode in ('loader','pin','slot2','temporary','direct')}


def layout(scheme,rank,i,cross):
    a=4096*((rank//8)^((rank+i)%2 if scheme[0]=='alternate' else 0))
    return [a,a+4096,0,7168,rank^8,'direct']


def paired(dest,groups,steps=12,reps=7,platforms='hp'):
    import json
    from statistics import median
    out=[]
    for p in platforms:
        for t in 'AB':
            wall={}
            for f in (ROOT/'data'/p/('28'+t)).glob('rank-*.jsonl'):
                for r in map(json.loads,f.read_text().splitlines()):
                    key=(r['case'],r['rep'])
                    wall[key]=max(wall.get(key,0),r['total']/steps)
            for ref,case in groups:
                ratios=[wall[ref,i]/wall[case,i] for i in range(reps)]
                out.append(dict(platform=p,trial=t,base=ref,case=case,speed=median(ratios),
                                wins=sum(v>1 for v in ratios),low=min(ratios),high=max(ratios)))
    LIB['BASE']['write'](dest/'contrast.csv',out)


def stats(r):
    mode=r['case'].split('_')[1]
    return LIB['stats'](dict(r,case='fixed_slot2') if mode in ('direct','temporary') else r)


def main(dest):
    rows=LIB['replay'](dest,ROOT,433,CASES,layout=layout,metrics=stats)
    paired(dest,[('fixed_temporary','fixed_direct'),('fixed_temporary','alternate_direct'),
                 ('alternate_temporary','alternate_direct'),('fixed_direct','alternate_direct')])
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
