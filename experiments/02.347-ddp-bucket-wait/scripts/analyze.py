"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
DELAYS=['clean','single','all']
SYNC=['ddp']
REPEATS=11


def union(intervals):
    total=end=0
    for a,b in sorted(intervals):
        if not 0<=a<=b<math.inf:
            raise ValueError('invalid bucket interval')
        total+=max(0,b-max(a,end))
        end=max(end,b)
    return total


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(d,i):[] for d in DELAYS for i in range(REPEATS)}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['delay'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        if len({r['loss'] for r in rows})!=1 or not 0<rows[0]['loss']<math.inf:
            raise ValueError('loss mismatch')
        for index,r in enumerate(rows):
            d,i=r['delay'],r['rep']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(347 if t=='A' else 1347,rank,16,t)
                    or not 0<=r['rel']<0.001 or not 0<r['device']<math.inf
                    or not 0<=r['wait']<r['total']<math.inf or (i,r['pos'])!=divmod(index,len(DELAYS))
                    or ((d=='all' or (d=='single' and rank==0)) and r['wait']<12000)):
                raise ValueError('invalid timing or gradient')
            buckets=r['buckets']
            if [(k,size) for k,size,*_ in buckets]!=[(0,28<<20),(1,28<<20),(2,8<<20)]:
                raise ValueError("unexpected layout")
            spans=[(a,b) for _,_,a,b in buckets]
            covered=union(spans)
            total=sum(b-a for a,b in spans)
            if max(b for _,b in spans)>r['device']+5:
                raise ValueError("completion after step")
            measures=dict(device=r['device'],wall=r['total'],covered=covered,summed=total,
                          duplicated=total-covered)
            for j,(a,b) in enumerate(spans):
                measures[f'ready{j}']=a
                measures[f'end{j}']=b
                measures[f'interval{j}']=b-a
            samples[d,i].append((r['pos'],measures))
    blocks={}
    for (d,i),rs in samples.items():
        if len({pos for pos,_ in rs})!=1:
            raise ValueError("rank order mismatch")
        blocks[d,i,'r0']=rs[0][1]
        blocks[d,i,'peers']={k:median(v[k] for _,v in rs[1:]) for k in rs[0][1]}
    for d in DELAYS:
        for who in ('r0','peers'):
            group=[blocks[d,i,who] for i in range(REPEATS)]
            yield dict(platform=pl,trial=t,delay=d,group=who,
                       **{k:median(b[k] for b in group) for k in group[0]},
                       **{k+'_delta':median(b[k]-blocks['clean',i,who][k] for i,b in enumerate(group))
                          for k in ('covered','device','summed')})


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['group']=='peers'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
