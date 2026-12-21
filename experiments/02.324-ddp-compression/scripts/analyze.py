"""Check full sweeps before measuring throughput ratios."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=['native','fp32','bf16','fp16']
CASES=[(b,m) for b in (128,2048) for m in MODES]


def volume(mode,calls):
    if calls!=3 or mode not in MODES:
        raise ValueError("invalid hook or number of calls")
    return 64 if mode in ('native','fp32') else 32


def process(folder,pl,n,t):
    BASE['verify_state'](folder,pl,n,8)
    samples={key:[] for key in CASES}
    for rank in range(8*n):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [(r['batch'],r['mode']) for r in rows]!=(CASES if t=='A' else CASES[::-1]):
            raise ValueError("missing or reordered configuration")
        for b in (128,2048):
            if len({(r['initial'],r['nonzero']) for r in rows if r['batch']==b})!=1:
                raise ValueError("unequal initialization")
        for r in rows:
            b,m=r['batch'],r['mode']
            volume(m,r['calls'])
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(324 if t=='A' else 1324,rank,8*n,t)
                    or r['buckets']!=[v*1048576 for v in (28,28,8)]
                    or not 0<=r['rel_grad']<math.inf or not 0<=r['rel_update']<math.inf
                    or not 0<=r['dropped']<=r['nonzero']<=16777216 or not r['nonzero']
                    or (m=='native' and any(r[x] for x in ('rel_grad','rel_update','dropped')))
                    or not 0<r['final']<r['initial']<math.inf or len(r['us'])!=7
                    or not all(0<u<math.inf for u in r['us'])):
                raise ValueError("invalid measurement")
            samples[b,m].append(r)
    for (b,m),rs in samples.items():
        slow=[max(v) for v in zip(*(r['us'] for r in rs),strict=True)]
        yield dict(platform=pl,nodes=n,trial=t,batch=b,mode=m,input_MiB=volume(m,rs[0]['calls']),
                   update_us=median(slow),worst_us=max(slow),
                   grad_pct=100*max(r['rel_grad'] for r in rs),
                   update_pct=100*max(r['rel_update'] for r in rs),
                   zero_pct=100*max(r['dropped']/r['nonzero'] for r in rs),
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
                    lookup[t,r['batch'],r['mode']]=r
            for b,m in CASES:
                if m=='native':
                    continue
                a,z=[lookup[t,b,'native']['update_us']/lookup[t,b,m]['update_us'] for t in 'AB']
                x,y=[lookup[t,b,'fp32']['update_us']/lookup[t,b,m]['update_us'] for t in 'AB']
                errors={k:max(lookup[t,b,m][k] for t in 'AB') for k in ('grad_pct','update_pct','zero_pct')}
                pairs.append(dict(platform=pl,nodes=n,batch=b,mode=m,vs_native_A=a,vs_native_B=z,
                                  vs_hook_A=x,vs_hook_B=y,both_gt3=int(min(a,z)>1.03),**errors))
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
