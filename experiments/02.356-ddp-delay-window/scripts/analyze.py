"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
STEPS=32
REPEATS=7
MODES=['continuous','drain']
CASES=['clean','before1','last1','before8','last8']


def schedule(case,i,rank):
    if case=='clean' or rank:
        return 0
    if case.endswith('1'):
        return 1000
    return 8000 if i%8==4 else 0


def process(root,pl,t,number,modes,cases,inject,steps=32,events=False):
    folder=root/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(m,c,i):[] for m in modes for c in cases for i in range(REPEATS)}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['mode'],r['case'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        for index,r in enumerate(rows):
            m,c,i=r['mode'],r['case'],r['rep']
            expected=[v for j in range(steps) if (v:=inject(c,j,rank))]
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(number if t=='A' else 1000+number,rank,16,t)
                    or not 0<=r['rel']<0.001 or not 0<r['host']<math.inf or not 0<=r['tail']<math.inf
                    or not math.isclose(r['total'],r['host']+r['tail'],abs_tol=0.01)
                    or r['buckets']!=[28<<20,28<<20,8<<20] or r['steps']!=steps
                    or (i,r['pos'])!=divmod(index,len(cases)*len(modes))
                    or len(expected)!=len(r['waits']) or sum(r['waits'])>r['host']
                    or any(not a<=b<math.inf for a,b in zip(expected,r['waits']))):
                raise ValueError('invalid timing, injection or update')
            if events and (len(r['ticks'])!=steps or not all(0<x<math.inf for x in r['ticks'])):
                raise ValueError('invalid step events')
            samples[m,c,i].append(r)
    blocks={}
    for key,rs in samples.items():
        if len({r['pos'] for r in rs})!=1:
            raise ValueError('rank order mismatch')
        waits=[sum(r['waits']) for r in rs]
        wall=max(r['total'] for r in rs)
        row=dict(wall=wall,step=wall/steps,wait_sum=sum(waits),wait_max=max(waits),
                 host0=rs[0]['host'],tail0=rs[0]['tail'],tail_peers=median(r['tail'] for r in rs[1:]))
        if events:
            gaps=[median(r['ticks'][j] for r in rs) for j in range(steps)]
            row.update(gap_p95=sorted(gaps)[math.ceil(.95*steps)-1],gap_max=max(gaps),
                       first=mean(gaps[:steps//4]),last=mean(gaps[-steps//4:]))
        blocks[key]=row
    for m in modes:
        baseline=[blocks[m,'clean',i] for i in range(REPEATS)]
        for c in cases:
            group=[blocks[m,c,i] for i in range(REPEATS)]
            delta=sorted(r['wall']-b['wall'] for r,b in zip(group,baseline))
            wait=median(b['wait_sum'] for b in group)
            yield dict(platform=pl,trial=t,mode=m,case=c,
                       **{k:median(b[k] for b in group) for k in group[0]},
                       delta=median(delta),lo=delta[1],hi=delta[-2],
                       exposure=median(delta)/wait if wait else '',
                       vs_clean=median(b['wall']/r['wall'] for r,b in zip(group,baseline)),
                       max_rel=max(r['rel'] for i in range(REPEATS) for r in samples[m,c,i]))


def replay(root,dest,number,modes,cases,inject,steps=32,events=False):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(root,pl,t,number,modes,cases,inject,steps,events)]
    BASE['write'](dest/'summary.csv',rows)
    return rows


def main(dest):
    rows=replay(ROOT,dest,356,MODES,CASES,schedule)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['case']!='clean'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
