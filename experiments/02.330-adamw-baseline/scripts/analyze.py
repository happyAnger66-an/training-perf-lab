"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['full','gather','foreach','foreach_shard','fused','fused_shard']
PHASES=['backbone_us','adam_us','publish_us']
MIB=1048576


def moments(mode,world):
    if mode not in MODES or world not in (8,16):
        raise ValueError("invalid split")
    return 128//world if mode=='gather' or mode.endswith('_shard') else 128


def validate(r,world):
    mode=r['mode']
    if (r['moments']!=moments(mode,world)*MIB or r['params']!=64*MIB or r['grads']!=64*MIB
            or not 0<r['cleared']<=r['before']<=r['peak']
            or not 0<=r['rel']<math.inf or (mode=='full' and r['rel']!=0)
            or not 0<r['final']<r['initial']<math.inf or len(r['us'])!=7
            or not all(0<u<math.inf for u in r['us']) or len(r['parts'])!=5
            or not all(len(v)==len(PHASES) and all(0<=x<math.inf for x in v) for v in r['parts'])):
        raise ValueError("invalid timing, state or accuracy")


def process(folder,pl,n,t):
    BASE['verify_state'](folder,pl,n,8)
    samples={m:[] for m in MODES}
    for rank in range(8*n):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [r['mode'] for r in rows]!=(MODES if t=='A' else MODES[::-1]):
            raise ValueError("missing or reordered configuration")
        if len({r['initial'] for r in rows})!=1:
            raise ValueError("unequal initialization")
        for r in rows:
            if (r['seed'],r['rank'],r['world'],r['trial'])!=(330 if t=='A' else 1330,rank,8*n,t):
                raise ValueError("unexpected rank or trial")
            validate(r,8*n)
            samples[r['mode']].append(r)
    for m,rs in samples.items():
        slow=[max(xs) for xs in zip(*(r['us'] for r in rs),strict=True)]
        phases={k:median(max(r['parts'][j][i] for r in rs) for j in range(5))
                for i,k in enumerate(PHASES)}
        memory={k+'_MiB':max(r[k] for r in rs)/MIB for k in ['params','grads','moments','before','cleared','peak']}
        yield dict(platform=pl,nodes=n,trial=t,mode=m,us=median(slow),worst_us=max(slow),
                   **memory,**phases,initial=mean(r['initial'] for r in rs),
                   final=mean(r['final'] for r in rs),accuracy_pass=int(all(r['rel']<0.001 for r in rs)),rel=f"{max(r['rel'] for r in rs):.6e}")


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
                    lookup[t,r['mode']]=r
            for m in MODES[1:]:
                baseline=m.split('_')[0] if m.endswith('_shard') else 'full'
                row=dict(platform=pl,nodes=n,mode=m,reference=baseline)
                for t in 'AB':
                    a,b=[lookup[t,k] for k in (baseline,m)]
                    row['saved_MiB_'+t]=a['peak_MiB']-b['peak_MiB']
                    row['vs_ref_'+t]=a['us']/b['us']
                row['both_gt3']=int(min(row['vs_ref_A'],row['vs_ref_B'])>1.03)
                row['accuracy_pass']=int(all(lookup[t,m]['accuracy_pass'] for t in 'AB'))
                row['both_gates']=row['accuracy_pass']*row['both_gt3']
                pairs.append(row)
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
