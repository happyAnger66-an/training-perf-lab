"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CASES=['clean','fixed1024','rotate1024','pad1024','fixed1536','rotate1536','pad1536']


def check_pair(left,right):
    a,b,n=left
    c,d,m=right
    if not (a==0 and b==c and 0<b<4096 and d==4096 and n>=b and m>=d-c):
        raise ValueError('invalid sample coverage')
    return n+m


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(c,i):[] for c in CASES for i in range(7)}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['case'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        for index,r in enumerate(rows):
            c,i=r['case'],r['rep']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(361 if t=='A' else 1361,rank,16,t)
                    or not 0<=r['rel']<math.inf or not 0<r['host']<math.inf or not 0<=r['tail']<math.inf
                    or not math.isclose(r['total'],r['host']+r['tail'],abs_tol=0.01)
                    or r['buckets']!=[28<<20,28<<20,8<<20] or r['steps']!=32
                    or (i,r['pos'])!=divmod(index,len(CASES)) or len(r['layout'])!=8 or r['waits']):
                raise ValueError('invalid timing or update')
            samples[c,i].append(r)
    wall={}
    counts={}
    for (c,i),rs in samples.items():
        if len({r['pos'] for r in rs})!=1:
            raise ValueError('rank order mismatch')
        extra=0 if c=='clean' else int(c[-4:])
        for j in range(8):
            total=0
            for k in range(0,16,2):
                left,right=[rs[q]['layout'][j] for q in (k,k+1)]
                total+=check_pair(left,right)
                split=2048-extra if j%2 and c.startswith('rotate') else 2048+extra
                if left[1]!=split or max(left[2],right[2])!=2048+extra:
                    raise ValueError('skew mismatch')
            if total!=32768+(16*extra if c.startswith('pad') else 0):
                raise ValueError('padding mismatch')
            counts[c]=total
        wall[c,i]=max(r['total'] for r in rs)
    for c in CASES:
        step=median(wall[c,i] for i in range(7))/32
        ref='fixed'+c[-4:] if c!='clean' else c
        err=max(r['rel'] for i in range(7) for r in samples[c,i])
        yield dict(platform=pl,trial=t,case=c,processed=counts[c],extra=counts[c]/32768-1,
                   step=step,valid_rows_s=32768e6/step,max_rel=f'{err:.6e}',valid=int(err<0.02),
                   vs_clean=median(wall['clean',i]/wall[c,i] for i in range(7)),
                   vs_fixed=median(wall[ref,i]/wall[c,i] for i in range(7)))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['case']!='clean'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
