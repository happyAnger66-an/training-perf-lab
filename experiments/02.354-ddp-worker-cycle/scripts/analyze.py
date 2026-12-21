"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['clean','p4','p5','p6']
CONFIGS=[(4,2),(5,2),(6,2)]
WARM=24
N=120


def expected(mode,rank,i):
    if rank:
        return 0
    if mode=='clean':
        return 0
    period=int(mode[1:])
    return 4*period if (i+WARM)%period==0 else 0


def predict(workers,mode):
    if mode=='clean':
        return 0
    return workers//math.gcd(workers,int(mode[1:]))


def p95(xs):
    return sorted(xs)[math.ceil(0.95*len(xs))-1]


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(d,m):[] for d in CONFIGS for m in MODES}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [(tuple(r['config']),r['mode']) for r in rows]!=(list(samples) if t=='A' else list(samples)[::-1]):
            raise ValueError("incomplete measurements")
        if len({r['initial'] for r in rows})!=1:
            raise ValueError("unequal starting loss")
        for r in rows:
            m=r['mode']
            cfg=tuple(r['config'])
            if (r['workers'],r['depth'])!=(cfg if rank==0 else (2,4)):
                raise ValueError('invalid worker settings')
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(354 if t=='A' else 1354,rank,16,t)
                    or r['bad']!=0 or r['checked']!=WARM+N or not 0<=r['rel']<0.001
                    or not 0<r['final']<r['initial']<math.inf or not 0<r['us']<math.inf
                    or len(r['ticks'])!=N or len(r['reads'])!=N
                    or not all(0<v<math.inf for v in r['ticks'])):
                raise ValueError('invalid measurement')
            for i,x in enumerate(r['reads']):
                if len(x)!=4 or not 0<=x[3]<r["workers"] or not all(0<=v<math.inf for v in x) or x[1]<expected(m,rank,i)*1000:
                    raise ValueError('invalid input sample')
            samples[cfg,m].append(r)
    for (d,m),rs in samples.items():
        times=[r['us']/N for r in rs]
        waits,sleeps,ages,ids=zip(*rs[0]['reads'])
        injected=[sum(expected(m,0,i) for i,w in enumerate(ids) if w==j) for j in range(d[0])]
        if sum(injected)!=(0 if m=='clean' else 480):
            raise ValueError('injection budget mismatch')
        share=max(injected)/480
        touched=sum(v>0 for v in injected)
        predicted=predict(d[0],m)
        if not all(math.isfinite(x) for x in injected):
            raise ValueError('invalid worker counts')
        peers=[median(r['ticks'][i] for r in rs[1:]) for i in range(N)]
        yield dict(platform=pl,trial=t,workers=d[0],factor=d[1],limit=d[0]*d[1],mode=m,step_us=max(times),rows_s=32768e6/max(times),
                   rank0_us=times[0],peer_us=median(times[1:]),next0_avg=mean(waits),
                   next0_p95=p95(waits),
                   max_share=share,touched=touched,predicted=predicted,sleep_avg=mean(sleeps),age_p50=median(ages),
                   peer_gap_p95=p95(peers),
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
                lookup[t,(r['workers'],r['factor']),r['mode']]=r
        for cfg in CONFIGS:
            for m in MODES:
                row=dict(platform=pl,workers=cfg[0],factor=cfg[1],mode=m)
                for t in 'AB':
                    r=lookup[t,cfg,m]
                    row['vs_clean_'+t]=lookup[t,cfg,'clean']['step_us']/r['step_us']
                    row['predicted']=r['predicted']
                    row['actual_'+t]=r['touched']
                    row['share_'+t]=r['max_share']
                    row['peer_p95_'+t]=r['peer_gap_p95']
                pairs.append(row)
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
