"""Check full sweeps before measuring throughput ratios."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CASES=[(1,'full')]+[(k,m) for k in (2,4,8) for m in ('each','last')]


def gate(k,m,calls,error):
    if calls!=3*(k if m=='each' else 1) or not 0<=error<1e-3:
        raise ValueError("unexpected all-reduces or inconsistent updates")


def process(folder,pl,n,t):
    BASE['verify_state'](folder,pl,n,8)
    samples={key:[] for key in CASES}
    for rank in range(8*n):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [(r['k'],r['mode']) for r in rows]!=(CASES if t=='A' else CASES[::-1]):
            raise ValueError("missing or reordered configuration")
        if len({r['initial'] for r in rows})!=1:
            raise ValueError("unequal initialization")
        for r in rows:
            k,m=r['k'],r['mode']
            gate(k,m,r['calls'],r['rel_same'])
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(323 if t=='A' else 1323,rank,8*n,t)
                    or r['buckets']!=[v*1048576 for v in (28,28,8)]
                    or not 0<=r['rel_full']<1 or not 0<r['final']<r['initial']<math.inf
                    or not r['extra']>0 or len(r['us'])!=7
                    or not all(0<u<math.inf for u in r['us'])):
                raise ValueError("invalid measurement")
            samples[k,m].append(r)
    for (k,m),rs in samples.items():
        slow=[max(v) for v in zip(*(r['us'] for r in rs),strict=True)]
        us=median(slow)
        yield dict(platform=pl,nodes=n,trial=t,k=k,mode=m,calls=rs[0]['calls'],
                   input_MiB=64*(k if m=='each' else 1),update_us=us,worst_us=max(slow),
                   rows_s=8*n*2048*1e6/us,extra_MiB=max(r['extra'] for r in rs)/1048576,
                   same=f"{max(r['rel_same'] for r in rs):.6e}",full=f"{max(r['rel_full'] for r in rs):.6e}",
                   initial=mean(r['initial'] for r in rs),final=mean(r['final'] for r in rs))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    pairs=[]
    for pl in 'hp':
        for n in (1,2):
            lookup={}
            for t in 'AB':
                for r in process(ROOT/'data'/pl/f'{n}8{t}',pl,n,t):
                    rows.append(r)
                    lookup[t,r['k'],r['mode']]=r['update_us']
            for k in (2,4,8):
                a,b=[lookup[t,k,'each']/lookup[t,k,'last'] for t in 'AB']
                x,y=[lookup[t,1,'full']/lookup[t,k,'last'] for t in 'AB']
                pairs.append(dict(platform=pl,nodes=n,k=k,last_vs_each_A=a,last_vs_each_B=b,
                                  last_vs_full_A=x,last_vs_full_B=y,both_gt3=int(min(a,b)>1.03)))
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
