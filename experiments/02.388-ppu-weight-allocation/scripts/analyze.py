"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
def total(sizes,w):
    if len(sizes)!=15 or any(x<2*w*w or x%512 for x in sizes):
        raise ValueError('invalid BF16 allocation')
    return sum(sizes)/2**20


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    summary=[]
    paired=[]
    for t in 'AB':
        folder=ROOT/'data/p'/f'28{t}'
        BASE['verify_state'](folder,'p',2,8)
        groups={(w,m):[] for w in (1024,1280,1536,1792,2048) for m in ('clean','reuse','mixed')}
        expected={(w,m,k) for w,m in groups for k in range(3)}
        for rank in range(16):
            rows=[json.loads(s) for s in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
            if len(rows)!=45 or {(r['width'],r['mode'],r['rep']) for r in rows}!=expected:
                raise ValueError('schedule')
            for r in rows:
                w,m=r['width'],r['mode']
                if (r['rank'],r['trial'],r['seed'])!=(rank,t,388 if t=='A' else 1388):
                    raise ValueError('run')
                values=r['allocated']
                groups[w,m].append((total(values,w),sum(values[:8])/2**20,values))
        for (w,m),obs in groups.items():
            first,second,samples=zip(*obs)
            sizes=[x/2**20 for xs in samples for x in xs]
            summary.append(dict(trial=t,width=w,mode=m,logical=2*w*w/2**20,
                                min_one=min(sizes),max_one=max(sizes),median8=median(second),
                                min15=min(first),median15=median(first),max15=max(first)))
            for size in sorted(set(sizes)):
                paired.append(dict(trial=t,width=w,mode=m,size=size,count=sizes.count(size)))
    BASE['write'](dest/'summary.csv',summary)
    BASE['write'](dest/'paired.csv',paired)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
