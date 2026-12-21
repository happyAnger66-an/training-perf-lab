"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['loop','foreach','fused']
CASES=[(n,m) for n in (1,2,16) for m in MODES]


def coverage(intervals):
    if not intervals:
        raise ValueError("empty intervals")
    end=busy=0
    for a,b in sorted(intervals):
        if not 0<=a<b<math.inf:
            raise ValueError("invalid interval")
        busy+=max(0,b-max(a,end))
        end=max(b,end)
    return busy,end-min(a for a,b in intervals)


def process(folder,pl,t):
    BASE['verify_state'](folder,pl,1,8)
    samples={key:[] for key in CASES}
    for rank in range(8):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [(r['count'],r['mode']) for r in rows]!=(CASES if t=='A' else CASES[::-1]):
            raise ValueError("missing or reordered configuration")
        for r in rows:
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=((331 if t=='A' else 1331)+rank,rank,8,t)
                    or not 0<=r['rel']<math.inf or not 0<r['trace_us']<math.inf
                    or r['extra']<0 or len(r['us'])!=7
                    or not all(0<u<math.inf for u in r['us'])):
                raise ValueError("invalid observation")
            samples[r['count'],r['mode']].append(r)
    for (n,m),rs in samples.items():
        us=median(max(xs) for xs in zip(*(r['us'] for r in rs),strict=True))
        counts=[len(r['kernels'])/4 for r in rs]
        cov=[coverage(r['kernels']) for r in rs]
        rel=max(r['rel'] for r in rs)
        yield dict(platform=pl,trial=t,count=n,mode=m,us=us,
                   min_calls=min(counts),max_calls=max(counts),
                   busy_pct=median(100*a/b for a,b in cov),trace_vs_base=max(r['trace_us'] for r in rs)/us,
                   extra_MiB=max(r['extra'] for r in rs)/1048576,rel=f"{rel:.6e}",passed=int(rel<0.001))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    pairs=[]
    for pl in 'hp':
        lookup={}
        for t in 'AB':
            for r in process(ROOT/'data'/pl/f'18{t}',pl,t):
                rows.append(r)
                lookup[t,r['count'],r['mode']]=r
        for n,m in CASES:
            a,b=[lookup[t,n,m] for t in 'AB']
            pairs.append(dict(platform=pl,count=n,mode=m,us_A=a['us'],us_B=b['us'],
                              calls_min=min(a['min_calls'],b['min_calls']),calls_max=max(a['max_calls'],b['max_calls']),
                              vs_loop_A=lookup['A',n,'loop']['us']/a['us'],
                              vs_loop_B=lookup['B',n,'loop']['us']/b['us'],
                              extra_MiB=max(a['extra_MiB'],b['extra_MiB'])))
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
