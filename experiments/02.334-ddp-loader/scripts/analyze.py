"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['resident','page0','pin0','pin1','pin2']
STEPS=8
WARM=8
WINDOWS=7


def budget(w):
    if w not in (0,1,2):
        raise ValueError("unexpected worker count")
    return w*8*2*8


def process(pl,n,t):
    folder=ROOT/'data'/pl/f'{n}8{t}'
    BASE['verify_state'](folder,pl,n,8)
    samples={m:[] for m in MODES}
    for rank in range(8*n):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [r['mode'] for r in rows]!=(MODES if t=='A' else MODES[::-1]):
            raise ValueError("incomplete measurements")
        if len({r['initial'] for r in rows})!=1:
            raise ValueError("nonidentical initial loss")
        for r in rows:
            m=r['mode']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(334 if t=='A' else 1334,rank,8*n,t)
                    or r['workers']!=(0 if m=='resident' else int(m[-1]))
                    or r['pinned']!=m.startswith('pin') or not 0<=r['first_ms']<math.inf
                    or not 0<=r['rel']<math.inf or not 0<r['final']<r['initial']<math.inf
                    or r['steps']!=WARM+WINDOWS*STEPS or len(r['us'])!=WINDOWS
                    or not all(0<v<math.inf for v in r['us'])
                    or len(r['wait_us'])!=WINDOWS*STEPS or not all(0<=v<math.inf for v in r['wait_us'])):
                raise ValueError("invalid observation")
            samples[m].append(r)
    for m,rs in samples.items():
        times=[max(values) for values in zip(*(r['us'] for r in rs),strict=True)]
        waits=sorted(v for r in rs for v in r['wait_us'])
        rel=max(r['rel'] for r in rs)
        yield dict(platform=pl,nodes=n,trial=t,mode=m,us=median(times),worst_us=max(times),
                   rows_s=n*8*2048*1e6/median(times),wait50_us=median(waits),
                   wait95_us=waits[math.ceil(0.95*len(waits))-1],
                   startup_ms=max(r['first_ms'] for r in rs),prefetch_MiB=budget(rs[0]['workers']),
                   initial=mean(r['initial'] for r in rs),final=mean(r['final'] for r in rs),
                   rel=f'{rel:.6e}',passed=int(rel<0.001))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    pairs=[]
    for pl in 'hp':
        for n in (1,2):
            lookup={}
            for t in 'AB':
                for r in process(pl,n,t):
                    rows.append(r)
                    lookup[t,r['mode']]=r
            for m in MODES[1:]:
                row=dict(platform=pl,nodes=n,mode=m)
                for t in 'AB':
                    current=lookup[t,m]['us']
                    row['vs_resident_'+t]=lookup[t,'resident']['us']/current
                    row['vs_pin0_'+t]=lookup[t,'pin0']['us']/current
                row['speed_pass']=int(min(row['vs_pin0_A'],row['vs_pin0_B'])>1.03)
                row['accuracy_pass']=min(lookup[t,m]['passed'] for t in 'AB')
                pairs.append(row)
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
