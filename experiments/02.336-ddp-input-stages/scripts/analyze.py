"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['resident','cached','pin0','pin2','direct']
STEPS=16
WARM=8
WINDOWS=7


NAMES=['prepare','copy_host','train_host','copy_device','train_device']


def p95(xs):
    if not xs:
        raise ValueError("empty sample")
    return sorted(xs)[math.ceil(0.95*len(xs))-1]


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
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(336 if t=='A' else 1336,rank,8*n,t)
                    or r['workers']!=(2 if m=='pin2' else 0)
                    or not 0<=r['rel']<math.inf or not 0<r['final']<r['initial']<math.inf
                    or r['steps']!=WARM+WINDOWS*STEPS or len(r['us'])!=WINDOWS
                    or not all(0<v<math.inf for v in r['us'])
                    or len(r['stages'])!=WINDOWS*STEPS or len(r['drains'])!=WINDOWS
                    or not all(0<=v<math.inf for v in r['drains'])
                    or not all(len(s)==5 and all(0<=v<math.inf for v in s) for s in r['stages'])):
                raise ValueError("invalid observation")
            samples[m].append(r)
    for m,rs in samples.items():
        times=[max(values) for values in zip(*(r['us'] for r in rs),strict=True)]
        stages={}
        for j,name in enumerate(NAMES):
            values=[s[j] for r in rs for s in r['stages']]
            stages[name+'_p50']=median(values)
            stages[name+'_p95']=p95(values)
            stages[name+'_slow']=median(max(r['stages'][i][j] for r in rs) for i in range(STEPS*WINDOWS))
        stages['drain_per_step']=median(v/STEPS for r in rs for v in r['drains'])
        for r in rs:
            for i,total in enumerate(r['us']):
                host=sum(sum(s[:3]) for s in r['stages'][i*STEPS:(i+1)*STEPS])+r['drains'][i]
                if host>total*STEPS+1:
                    raise ValueError("inconsistent host timing")
        rel=max(r['rel'] for r in rs)
        yield dict(platform=pl,nodes=n,trial=t,mode=m,us=median(times),worst_us=max(times),
                   **stages,initial=mean(r['initial'] for r in rs),final=mean(r['final'] for r in rs),
                   rel=f'{rel:.6e}',passed=int(rel<0.001))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    pairs=[]
    for pl in 'hp':
        for n in (2,):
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
