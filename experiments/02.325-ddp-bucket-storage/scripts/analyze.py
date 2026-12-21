"""Check full sweeps before measuring throughput ratios."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CASES=[(v,n,m) for v in (True,False) for n in (True,False) for m in ('each','last')]
MIB=1048576


def deltas(before,cleared,peak):
    if not 0<cleared<=before<=peak:
        raise ValueError("inconsistent allocator counters")
    return peak-before,peak-cleared


def process(folder,pl,n,t):
    BASE['verify_state'](folder,pl,n,8)
    samples={key:[] for key in CASES}
    for rank in range(8*n):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [(r['view'],r['none'],r['mode']) for r in rows]!=(CASES if t=='A' else CASES[::-1]):
            raise ValueError("missing or reordered configuration")
        if len({r['initial'] for r in rows})!=1:
            raise ValueError("unequal initialization")
        for r in rows:
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(325 if t=='A' else 1325,rank,8*n,t)
                    or r['buckets']!=[v*MIB for v in (28,28,8)] or not 0<=r['rel']<0.001
                    or not 0<r['final']<r['initial']<math.inf or len(r['us'])!=7
                    or not all(0<u<math.inf for u in r['us']) or len(r['trace'])!=7):
                raise ValueError("invalid measurement")
            last=0
            for a in r['trace']:
                if (not last<=a['peak'] or not 0<a['live']<=a['peak']
                        or not all(0<=a[k]<=16 for k in ('stores','views','reused'))):
                    raise ValueError("invalid storage count")
                last=a['peak']
            samples[r['view'],r['none'],r['mode']].append(r)
    for (v,z,m),rs in samples.items():
        slow=[max(xs) for xs in zip(*(r['us'] for r in rs),strict=True)]
        trace=[r['trace'] for r in rs]
        for tr in trace:
            deltas(tr[0]['live'],tr[1]['live'],tr[-1]['peak'])
        live=[max(a['live'] for a in stage)/MIB for stage in zip(*trace,strict=True)]
        peak=max(tr[-1]['peak'] for tr in trace)/MIB
        x,y=deltas(live[0],live[1],peak)
        counts={}
        for key in ('views','stores','reused'):
            seqs={tuple(a[key] for a in tr) for tr in trace}
            counts[key]='|'.join('/'.join(map(str,seq)) for seq in sorted(seqs))
        yield dict(platform=pl,nodes=n,trial=t,view=int(v),set_none=int(z),mode=m,
                   before=live[0],cleared=live[1],first=live[2],fourth=live[5],peak=peak,
                   from_before=x,from_clear=y,**counts,us=median(slow),worst_us=max(slow),
                   initial=mean(r['initial'] for r in rs),final=mean(r['final'] for r in rs),
                   rel=f"{max(r['rel'] for r in rs):.6e}")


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
                    lookup[t,r['view'],r['set_none'],r['mode']]=r
            for v in (0,1):
                for m in ('each','last'):
                    row=dict(platform=pl,nodes=n,view=v,mode=m)
                    for t in 'AB':
                        a,b=[lookup[t,v,z,m] for z in (1,0)]
                        row['saved_MiB_'+t]=a['peak']-b['peak']
                        row['zero_vs_none_'+t]=a['us']/b['us']
                    pairs.append(row)
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
