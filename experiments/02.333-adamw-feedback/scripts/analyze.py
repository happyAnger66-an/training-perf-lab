"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
STEPS=(1,5,20,41)


def check(x):
    if not 0<=x<math.inf:
        raise ValueError("invalid deviation")
    return int(x<0.001)


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    order=('bf16','fp32') if t=='A' else ('fp32','bf16')
    samples={(p,i):[] for p in order for i in STEPS}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if [(r['precision'],r['step']) for r in rows]!=list(samples):
            raise ValueError("incomplete checkpoints")
        for r in rows:
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(333 if t=='A' else 1333,rank,16,t)
                    or not all(0<v<math.inf for v in r['losses']) or len(r['losses'])!=3
                    or not all(0<=r[k+'_diff']<=16777216 for k in ('shared','live'))):
                raise ValueError("invalid observation")
            for k in ('grad','live','shared'):
                check(r[k])
            samples[r['precision'],r['step']].append(r)
    for (p,i),rs in samples.items():
        if len({r['matmul'] for r in rs})!=1:
            raise ValueError("precision settings differ")
        row=dict(platform=pl,trial=t,precision=p,step=i,matmul=rs[0]['matmul'])
        for k in ('grad','shared','live'):
            x=max(r[k] for r in rs)
            row[k]=f'{x:.7e}'
            if k!='grad':
                row[k+'_pass']=check(x)
                row[k+'_diff']=max(r[k+'_diff'] for r in rs)
        for j,k in enumerate(('base','shared','live')):
            row[k+'_loss']=mean(r['losses'][j] for r in rs)
        yield row


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['step']==41])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
