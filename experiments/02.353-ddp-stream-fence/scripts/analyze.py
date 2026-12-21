"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CAPS=[4,25,64]
DOSES=[0,250,500,1000,2000,4000,8000]
SITES=['queued','fenced']
REPEATS=11
LAYOUTS={4:[4]*16,25:[28,28,8],64:[64]}


def exposure(delta,wait):
    return delta/wait if wait else ''


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(cap,s,d,i):[] for cap in CAPS for s in SITES for d in DOSES for i in range(REPEATS)}
    caps=CAPS if t=='A' else CAPS[::-1]
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['cap'],r['site'],r['dose'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        if len({r['loss'] for r in rows})!=1 or not 0<rows[0]['loss']<math.inf:
            raise ValueError('loss mismatch')
        for index,r in enumerate(rows):
            cap,s,d,i=r['cap'],r['site'],r['dose'],r['rep']
            block,pos=divmod(index,len(SITES)*len(DOSES))
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(353 if t=='A' else 1353,rank,16,t)
                    or not 0<=r['rel']<0.001 or not 0<r['host']<math.inf or not 0<=r['drain']<math.inf
                    or not math.isclose(r['total'],r['host']+r['drain'],abs_tol=0.01)
                    or r['buckets']!=[v<<20 for v in LAYOUTS[cap]]
                    or (cap,i,r['pos'])!=(caps[block//REPEATS],block%REPEATS,pos)
                    or not 0<=r['wait']+r['fence']<=r['host']+0.01
                    or ((r['fence']>0)!=(rank==0 and s=='fenced'))
                    or (r['wait']<d if rank==0 and d else r['wait']!=0)):
                raise ValueError('invalid timing or gradient')
            samples[cap,s,d,i].append(r)
    blocks={}
    for key,rs in samples.items():
        if len({r['pos'] for r in rs})!=1:
            raise ValueError('rank order mismatch')
        blocks[key]=dict(slowest=max(r['total'] for r in rs),rank0=rs[0]['total'],
                         peer=median(r['total'] for r in rs[1:]),wait=rs[0]['wait'],
                         drain=rs[0]['drain'],fence=rs[0]['fence'])
    for cap in CAPS:
        for s in SITES:
            baseline=[blocks[cap,s,0,i] for i in range(REPEATS)]
            for d in DOSES:
                group=[blocks[cap,s,d,i] for i in range(REPEATS)]
                def diff(name):
                    return [r[name]-b[name] for r,b in zip(group,baseline)]
                delta=sorted(diff('slowest'))
                wait=median(b['wait'] for b in group)
                yield dict(platform=pl,trial=t,cap=cap,site=s,dose=d,
                           **{k:median(b[k] for b in group) for k in group[0]},
                           delta=median(delta),lo=delta[1],hi=delta[-2],
                           exposure=exposure(median(delta),wait),
                           peer_delta=median(diff('peer')),drain_delta=median(diff('drain')))


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    pairs=[]
    for r in rows:
        if r['site']!=SITES[0] or r['dose']==0:
            continue
        keys=['platform','trial','cap','dose']
        other=next(b for b in rows if b['site']==SITES[1] and all(b[k]==r[k] for k in keys))
        pairs.append({**{k:r[k] for k in keys},
                      **{b['site']+'_'+k:b[k] for b in (r,other) for k in ('wait','delta','exposure','fence')},
                      'diff':r['delta']-other['delta']})
    BASE['write'](dest/'paired.csv',pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
