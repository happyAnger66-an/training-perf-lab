"""Replay whole-world correctness checks without a GPU."""
import json
import math
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))


def collect(pl,t,number,expected,fields):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    result={}
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(expected) or {tuple(r[k] for k in fields) for r in rows}!=expected:
            raise ValueError('schedule mismatch')
        for r in rows:
            key=tuple(r[k] for k in fields)
            if (r.pop('rank'),r['world'],r['trial'],r['seed'])!=(rank,16,t,number if t=='A' else number+1000):
                raise ValueError('run mismatch')
            n=r.pop('n')
            if n!=size(r['i'],rank) or r['count']!=sum(size(r['i'],j) for j in range(16)):
                raise ValueError('wrong count')
            if r!=result.setdefault(key,r):
                raise ValueError('rank disagreement')
    return result


CASES=['pre','post','early','adjusted']
SHAPES=[(1,64),(4,128),(12,257),(16,512)]


def size(i,rank):
    active,n=SHAPES[i]
    return n if rank<active else 0


def clipped(norm,target):
    return norm*min(1.,target/(norm+1e-6))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[]
    keys={(i,k,c) for i in range(4) for k in [.5,2.] for c in CASES}
    for pl in 'hp':
        for t in 'AB':
            result=collect(pl,t,373,keys,['i','ratio','case'])
            for (i,k,c),r in result.items():
                ref=result[i,k,'pre']
                d=r['count']*64
                predicted=clipped(r['before'],r['target'])/(d if c in ('early','adjusted') else 1)
                if (not 0<=r['rel']<math.inf or not 0<r['after']<math.inf
                        or r['target']!=ref['initial']*k*(d if c=='adjusted' else 1)
                        or not math.isclose(predicted,r['after'],rel_tol=1e-4)
                        or (c!='early' and r['rel']>=.02)):
                    raise ValueError('clip mismatch')
                rows.append(dict(platform=pl,trial=t,count=r['count'],denom=d,ratio=k,case=c,
                                 before=r['before'],target=r['target'],after=r['after'],
                                 norm_ratio=f"{r['after']/ref['after']:.8e}",rel=f"{r['rel']:.8e}"))
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['case']!='pre'])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
