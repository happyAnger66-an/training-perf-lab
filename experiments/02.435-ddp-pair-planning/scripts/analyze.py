"""Validate row assignments, event lifetimes and per-window memory counters."""
from pathlib import Path
from runpy import run_path
import sys
import json
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.431-ddp-skew-order/scripts/analyze.py'))
from functools import lru_cache
from itertools import product

SIZES=(7168,4352,6656,4608,6912,4096,6144,4352,7168,4480,6400,4224)
POLICIES=('fixed','alternate','mean','burst')
CASES={f'{policy}_{mode}':(policy,mode) for policy in POLICIES
       for mode in ('loader','pin','cap2','slot2')}


def score(load):
    # Worst endpoint, both for a 12-step window and two consecutive batches.
    total=abs(sum(load))
    pair=max(abs(a+b) for a,b in zip(load,load[1:]))
    return total,pair


@lru_cache(None)
def choose(policy,pair):
    if policy=='fixed':
        return (0,)*12
    if policy=='alternate':
        return tuple((pair+i)%2 for i in range(12))
    deltas=[SIZES[(i+pair)%12]-4096 for i in range(12)]
    options=[]
    for tail in product((0,1),repeat=11):
        bits=(pair%2,)+tail
        total,burst=score([(-d if b else d) for b,d in zip(bits,deltas)])
        if policy=='mean':
            options.append((total,burst,bits))
        elif policy=='burst' and total<=12*512:
            options.append((burst,total,bits))
    return min(options)[2]


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    pair=rank%8
    a=4096*((rank//8)^choose(policy,pair)[i])
    return [a,a+4096,0,SIZES[(i+pair)%12],rank^8,'direct']


def adjacent(xs):
    if len(xs)<2:
        raise ValueError('two batches needed')
    return max(a+b for a,b in zip(xs,xs[1:]))/2**20


def main(dest):
    rows=LIB['replay'](dest,ROOT,435,CASES,layout=layout)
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
