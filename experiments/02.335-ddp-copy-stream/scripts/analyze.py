"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['resident']+[s+'_'+m for s in ('cached','loader') for m in ('same','one','dual')]
STEPS=24
WARM=8
WINDOWS=7


def slots(mode):
    if mode not in MODES:
        raise ValueError("invalid mode")
    if mode=='resident':
        return 0
    return 1 if mode.endswith('one') else 2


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
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(335 if t=='A' else 1335,rank,8*n,t)
                    or r['workers']!=int(m.startswith('loader')) or r['slots']!=slots(m)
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
                   slots_MiB=8*slots(m),
                   initial=mean(r['initial'] for r in rs),final=mean(r['final'] for r in rs),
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
            for source in ('cached','loader'):
                row=dict(platform=pl,nodes=n,source=source)
                for t in 'AB':
                    same,one,dual=[lookup[t,source+'_'+s]['us'] for s in ('same','one','dual')]
                    row['dual_vs_same_'+t]=same/dual
                    row['dual_vs_one_'+t]=one/dual
                    row['dual_vs_resident_'+t]=lookup[t,'resident']['us']/dual
                row['speed_pass']=int(min(row['dual_vs_same_A'],row['dual_vs_same_B'])>1.03)
                row['accuracy_pass']=min(lookup[t,source+'_'+s]['passed'] for t in 'AB' for s in ('same','one','dual'))
                pairs.append(row)
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
