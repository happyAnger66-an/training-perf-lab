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
SYNC=['local','ddp']
REPEATS=11


def work(row):
    if not 0<=row['wait']<row['total']<math.inf:
        raise ValueError('invalid wall time')
    return row['total']-row['wait']


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(s,d,i):[] for s in SYNC for d in DELAYS for i in range(REPEATS)}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['sync'],r['delay'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        if len({r['loss'] for r in rows})!=1 or not 0<rows[0]['loss']<math.inf:
            raise ValueError('loss mismatch')
        for index,r in enumerate(rows):
            s,d,i=r['sync'],r['delay'],r['rep']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(346 if t=='A' else 1346,rank,16,t)
                    or not 0<=r['rel']<0.001 or not 0<r['host']<math.inf or not 0<=r['drain']<math.inf
                    or not math.isclose(work(r),r['host']+r['drain'],abs_tol=0.01)
                    or (i,r['pos'])!=divmod(index,6)
                    or ((d=='all' or (d=='single' and rank==0)) and r['wait']<12000)):
                raise ValueError('invalid timing or gradient')
            samples[s,d,i].append(r)
    blocks={}
    for (s,d,i),rs in samples.items():
        if len({r['pos'] for r in rs})!=1:
            raise ValueError('rank order mismatch')
        blocks[s,d,i]=dict(slowest=max(r['total'] for r in rs),rank0=work(rs[0]),
                            peer=median(work(r) for r in rs[1:]),peer_host=median(r['host'] for r in rs[1:]),
                            peer_drain=median(r['drain'] for r in rs[1:]),delay0=rs[0]['wait'])
    for s in SYNC:
        for d in DELAYS:
            group=[blocks[s,d,i] for i in range(REPEATS)]
            yield dict(platform=pl,trial=t,sync=s,delay=d,
                       **{k:median(b[k] for b in group) for k in group[0]},
                       **{k+'_delta':median(b[k]-blocks[s,'clean',i][k] for i,b in enumerate(group))
                          for k in ('peer','slowest','rank0')})


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['delay']!='clean'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
