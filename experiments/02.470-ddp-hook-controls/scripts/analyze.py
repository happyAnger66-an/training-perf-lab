"""Replay DDP bucket experiment 470."""
from statistics import mean
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.468-ddp-bucket-pipeline/scripts/analyze.py'))

CAPS=(25,4,16,64)
GROUPS={prefix+str(cap):cap for cap in CAPS for prefix in 'bhv'}
PAIRS=[(a+str(v),b+str(v)) for v in CAPS for a,b in ('bh','hv','bv')]
analyze=LIB['analyze']


def decompose(row,buckets,start,end):
    if [(j,n) for j,n,x,y in row]!=list(enumerate(buckets)):
        raise ValueError('hook bucket mismatch')
    previous=start
    last=start
    union=total=0
    for j,n,x,y in row:
        if not previous<=x<=y<=end:
            raise ValueError('unexpected event order')
        union+=max(0,y-max(x,last))
        total+=y-x
        previous=x
        last=max(last,y)
    first=row[0][2]
    return dict(to_ready=first-start,spread=previous-first,tail=last-previous,drain=end-last,
                union=union,interval_sum=total,multiplicity=total-union,holes=last-first-union)


def timeline(r):
    t=r['trace']
    if r['case'][0]!='v':
        return {k:'' for k in decompose([[0,1,0,0]],[1],0,0)}
    g=t['gpu']
    intervals=[decompose(row,r['buckets'],start,end) for row,start,end in zip(
        t['communication'],g['forward'],g['backward'],strict=True)]
    return {k:mean(v[k] for v in intervals[1:]) for k in intervals[0]}



def main(dest):
    LIB['analyze'](ROOT,dest,470,groups=GROUPS,modes=('e001',),track=True,pairs=PAIRS,extra=timeline)


if __name__=='__main__':
    main(ROOT/'reports')
