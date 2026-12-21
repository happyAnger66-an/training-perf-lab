"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['clean','burst','steady']
DEPTHS=[1,4]
WARM=16
N=128


def expected(mode,rank,i):
    if rank:
        return 0
    if mode=='steady':
        return 14
    return 24 if mode=='burst' and (i+WARM)%16==10 else 0


def p95(xs):
    return sorted(xs)[math.ceil(0.95*len(xs))-1]


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(d,m):[] for d in DEPTHS for m in MODES}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [(r['depth'],r['mode']) for r in rows]!=(list(samples) if t=='A' else list(samples)[::-1]):
            raise ValueError("incomplete measurements")
        if len({r['initial'] for r in rows})!=1:
            raise ValueError("unequal starting loss")
        for r in rows:
            m=r['mode']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(344 if t=='A' else 1344,rank,16,t)
                    or r['bad']!=0 or r['checked']!=WARM+N or not 0<=r['rel']<0.001
                    or not 0<r['final']<r['initial']<math.inf or not 0<r['us']<math.inf
                    or len(r['ticks'])!=N or len(r['reads'])!=N
                    or not all(0<v<math.inf for v in r['ticks'])):
                raise ValueError('invalid measurement')
            for i,x in enumerate(r['reads']):
                if len(x)!=3 or not all(0<=v<math.inf for v in x) or x[1]<expected(m,rank,i)*1000:
                    raise ValueError('invalid input sample')
            samples[r['depth'],m].append(r)
    for (d,m),rs in samples.items():
        times=[r['us']/N for r in rs]
        waits,sleeps,ages=zip(*rs[0]['reads'])
        peers=[median(r['ticks'][i] for r in rs[1:]) for i in range(N)]
        late=[i for i in range(N) if i%16==10]
        yield dict(platform=pl,trial=t,depth=d,mode=m,step_us=max(times),rows_s=32768e6/max(times),
                   rank0_us=times[0],peer_us=median(times[1:]),next0_avg=mean(waits),
                   next0_p95=p95(waits),target_next=median(waits[i] for i in late),
                   sleep_avg=mean(sleeps),age_p50=median(ages),
                   peer_gap_p95=p95(peers),peer_target=median(peers[i] for i in late),
                   head_us=mean(peers[:32]),tail_us=mean(peers[-32:]),
                   initial=mean(r['initial'] for r in rs),final=mean(r['final'] for r in rs),
                   rel=f"{max(r['rel'] for r in rs):.6e}")


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    pairs=[]
    for pl in 'hp':
        lookup={}
        for t in 'AB':
            for r in process(pl,t):
                rows.append(r)
                lookup[t,r['depth'],r['mode']]=r['step_us']
        for m in MODES:
            row=dict(platform=pl,mode=m)
            for t in 'AB':
                row['deep_vs_shallow_'+t]=lookup[t,1,m]/lookup[t,4,m]
                for d in DEPTHS:
                    row[f'd{d}_vs_clean_{t}']=lookup[t,d,'clean']/lookup[t,d,m]
            row['gain']=int(min(row['deep_vs_shallow_A'],row['deep_vs_shallow_B'])>1.03)
            pairs.append(row)
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
