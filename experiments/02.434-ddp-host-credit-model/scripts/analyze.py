"""Validate row assignments, event lifetimes and per-window memory counters."""
from pathlib import Path
from runpy import run_path
import sys
import json
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.431-ddp-skew-order/scripts/analyze.py'))
SIZES=(4480,7168,5120,5632,4224,6144,6400,6912,4352,6656,4608,4096)
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate','greedy')
       for mode in ('loader','pin','cap2','slot2')}


def direction(policy,pair,i):
    if policy=='fixed':
        return 0
    if policy=='alternate':
        return (pair+i)%2
    if policy!='greedy':
        raise ValueError(policy)
    gap=0
    for j in range(i+1):
        reverse=int(gap>0) if gap else pair%2
        excess=SIZES[(j+pair)%12]-4096
        gap+=(-1 if reverse else 1)*excess
    return reverse


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    pair=rank%8
    n=SIZES[(i+pair)%12]
    a=4096*((rank//8)^direction(policy,pair,i))
    return [a,a+4096,0,n,rank^8,'direct']


def adjacent(xs):
    if len(xs)<2:
        raise ValueError('two batches needed')
    return max(a+b for a,b in zip(xs,xs[1:]))/2**20


def main(dest):
    rows=LIB['replay'](dest,ROOT,434,CASES,layout=layout)
    summaries=[]
    details=[]
    for p in 'hp':
        for t in 'AB':
            folder=ROOT/'data'/p/('28'+t)
            for f in sorted(folder.glob('rank-*.jsonl')):
                for r in map(json.loads,f.read_text().splitlines()):
                    if not r['case'].endswith('_cap2'):
                        continue
                    lengths=[s[3] if s[0]==0 else 8192-s[3] for s in r['schedule']]
                    tr=r['trace']
                    units=tr['allocated']
                    if len(units)!=12 or any(a<n*6144 for a,n in zip(units,lengths)):
                        raise ValueError('invalid allocation record')
                    actual=LIB['stats'](r)['extra']
                    logical=adjacent([v*6144 for v in lengths])
                    upper=adjacent(units)
                    details.append(dict(platform=p,trial=t,case=r['case'],rank=r['rank'],rep=r['rep'],
                                        logical=logical,pred=upper,actual=actual,
                                        err=actual-upper,logical_err=actual-logical))
    if len(details)!=len(CASES)//4*2*2*7*16:
        raise ValueError('unexpected observation count')
    for p in 'hp':
        for c in CASES:
            d=[r for r in details if r['platform']==p and r['case']==c]
            if not d:
                continue
            summaries.append(dict(platform=p,case=c,n=len(d),mae=mean(abs(r['err']) for r in d),
                                  logical_mae=mean(abs(r['logical_err']) for r in d),
                                  exact=sum(abs(r['err'])<.01 for r in d),
                                  exceeds=sum(r['err']>.01 for r in d),
                                  largest=max(r['err'] for r in d),smallest=min(r['err'] for r in d),
                                  max_pred=max(r['pred'] for r in d),max_actual=max(r['actual'] for r in d)))
    LIB['BASE']['write'](dest/'forecast.csv',details)
    LIB['BASE']['write'](dest/'accuracy.csv',summaries)
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
