"""Rebuild each forward peak from actual retained allocations."""
import json
from pathlib import Path
from runpy import run_path
from statistics import mean

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.496-ddp-one-model/scripts/analyze.py'))
UNIT=2**20


def explain(a,rows,peak):
    if min(a.values())<=0:
        raise ValueError('missing allocation')
    kept=a['start']+a['weight']+a['relu']+a['residual']
    diff=kept+a['diff']+a['pred']
    square=kept+a['diff']+a['square']
    return dict(weight=a['weight']/UNIT-30,acts=(a['relu']+a['residual'])/UNIT-62*rows/1024,
                temps=(a['diff']+max(a['pred'],a['square']))/UNIT-8*rows/1024,
                diff_error=abs(diff-a['at_diff'])/UNIT,square_error=abs(square-a['at_square'])/UNIT,
                ideal_error=abs(peak-kept-8*1024*rows)/UNIT,
                error=abs(peak-max(diff,square))/UNIT)


def main(dest):
    LIB['analyze'](ROOT,dest,500)
    groups={}
    for p in 'hp':
        for t in 'AB':
            for rank in range(16):
                path=ROOT/'data'/p/('28'+t)/f'rank-{rank:02}.jsonl'
                for r in map(json.loads,path.read_text().splitlines()):
                    c=r['cut']
                    for i,a in zip(range(6),r['ledger'],strict=True):
                        j=i%2
                        peak=r['marks'][7*(i//2)+2+2*j]['allocated_bytes_peak']
                        x=explain(a,c if j==0 else 4096-c,peak)
                        groups.setdefault((p,t,c,r['policy'],j),[]).append(x)
    records=[]
    for (p,t,c,s,j),v in sorted(groups.items()):
        records.append(dict(p=p,trial=t,cut=c,policy=s,micro=j,n=len(v),
                            **{k:mean(x[k] for x in v) for k in v[0]},
                            worst=max(x['error'] for x in v)))
    LIB['BASE']['write'](dest/'ledger.csv',records)


if __name__=='__main__':
    main(ROOT/'reports')
