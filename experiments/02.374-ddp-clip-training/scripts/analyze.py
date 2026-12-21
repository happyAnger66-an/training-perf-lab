"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))

CASES=['oracle','device','loop','foreach','async','item']


def size(i,rank):
    return 512+128*((i*3+rank*5)%9)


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
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(374 if t=='A' else 1374,rank,16,t)
                    or not 0<=r['rel']<math.inf or not 0<r['host']<math.inf or not 0<=r['tail']<math.inf
                    or not math.isclose(r['total'],r['host']+r['tail'],abs_tol=0.01)
                    or len(r['norms'])!=32 or not all(0<x<math.inf for x in r['norms'])
                    or r['buckets']!=[28<<20,28<<20,8<<20] or r['steps']!=32
                    or (i,r['pos'])!=divmod(index,len(CASES)) or r['local']!=[size(j,rank) for j in range(32)] or len(r['counts'])!=32):
                raise ValueError('invalid timing or update')
            samples[c,i].append(r)
    wall={}
    counts={}
    for (c,i),rs in samples.items():
        if len({r['pos'] for r in rs})!=1:
            raise ValueError('rank order mismatch')
        totals=[sum(r['local'][j] for r in rs) for j in range(32)]
        if any(r['counts']!=totals for r in rs) or len(set(totals))<2:
            raise ValueError('wrong or constant global count')
        counts[c]=sum(totals)
        wall[c,i]=max(r['total'] for r in rs)
    for c in CASES:
        step=median(wall[c,i] for i in range(7))/32
        err=max(r['rel'] for i in range(7) for r in samples[c,i])
        if not err<.02:
            raise ValueError('accumulated update mismatch')
        norms=[v for i in range(7) for r in samples[c,i] for v in r['norms']]
        yield dict(platform=pl,trial=t,case=c,valid_rows=counts[c],step_us=step,
                   min_norm=min(norms),max_norm=max(norms),clipped=mean(x>.03 for x in norms),
                   rows_s=counts[c]*1e6/(32*step),max_rel=f'{err:.6e}',
                   vs_oracle=median(wall['oracle',i]/wall[c,i] for i in range(7)),
                   vs_item=median(wall['item',i]/wall[c,i] for i in range(7)),
                   vs_device=median(wall['device',i]/wall[c,i] for i in range(7)))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['case']!='oracle'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
