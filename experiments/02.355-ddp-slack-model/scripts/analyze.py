"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
BATCHES=[512,2048,4096]
DOSES=[0,375,750,1500,3000,4000,6000]
SITES=['last']
REPEATS=11
LAYOUT=[28,28,8]


def exposure(delta,wait):
    return delta/wait if wait else ''


def process(pl,t):
    folder=ROOT/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(batch,s,d,i):[] for batch in BATCHES for s in SITES for d in DOSES for i in range(REPEATS)}
    batches=BATCHES if t=='A' else BATCHES[::-1]
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['batch'],r['site'],r['dose'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        if any(len({r['loss'] for r in rows if r['batch']==b})!=1 for b in BATCHES) or not all(0<r['loss']<math.inf for r in rows):
            raise ValueError('loss mismatch')
        for index,r in enumerate(rows):
            batch,s,d,i=r['batch'],r['site'],r['dose'],r['rep']
            block,pos=divmod(index,len(SITES)*len(DOSES))
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(355 if t=='A' else 1355,rank,16,t)
                    or not 0<=r['rel']<0.001 or not 0<r['host']<math.inf or not 0<=r['drain']<math.inf
                    or not math.isclose(r['total'],r['host']+r['drain'],abs_tol=0.01)
                    or r['buckets']!=[v<<20 for v in LAYOUT]
                    or (batch,i,r['pos'])!=(batches[block//REPEATS],block%REPEATS,pos)
                    or not 0<=r['wait']<=r['host']
                    or (r['wait']<d if rank==0 and d else r['wait']!=0)):
                raise ValueError('invalid timing or gradient')
            samples[batch,s,d,i].append(r)
    blocks={}
    for key,rs in samples.items():
        if len({r['pos'] for r in rs})!=1:
            raise ValueError('rank order mismatch')
        blocks[key]=dict(slowest=max(r['total'] for r in rs),rank0=rs[0]['total'],
                         peer=median(r['total'] for r in rs[1:]),wait=rs[0]['wait'],
                         drain=rs[0]['drain'])
    for batch in BATCHES:
        for s in SITES:
            baseline=[blocks[batch,s,0,i] for i in range(REPEATS)]
            for d in DOSES:
                group=[blocks[batch,s,d,i] for i in range(REPEATS)]
                def diff(name):
                    return [r[name]-b[name] for r,b in zip(group,baseline)]
                delta=sorted(diff('slowest'))
                wait=median(b['wait'] for b in group)
                yield dict(platform=pl,trial=t,batch=batch,site=s,dose=d,
                           **{k:median(b[k] for b in group) for k in group[0]},
                           delta=median(delta),lo=delta[1],hi=delta[-2],
                           exposure=exposure(median(delta),wait),
                           peer_delta=median(diff('peer')),drain_delta=median(diff('drain')))


def predict(wait,slack):
    return max(0,wait-slack)


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(pl,t)]
    BASE['write'](dest/'summary.csv',rows)
    pairs=[]
    points=[]
    for pl in 'hp':
        for batch in BATCHES:
            for t in 'AB':
                group={r['dose']:r for r in rows if (r['platform'],r['batch'],r['trial'])==(pl,batch,t)}
                cal=group[4000]
                fitted=max(0,cal['wait']-cal['delta'])
                if t=='A':
                    prior=fitted
                models=dict(full=0,drain=group[0]['drain'],fit=fitted)
                if t=='B':
                    models['transfer']=prior
                errors={k:[] for k in models}
                for d,r in group.items():
                    if d in (0,4000):
                        continue
                    point=dict(platform=pl,batch=batch,trial=t,dose=d,wait=r['wait'],observed=r['delta'],transfer='')
                    for k,s in models.items():
                        point[k]=predict(r['wait'],s)
                        errors[k].append(abs(point[k]-r['delta']))
                    points.append(point)
                pairs.append(dict(platform=pl,batch=batch,trial=t,drain=group[0]['drain'],fit=fitted,
                                  full_mae=sum(errors['full'])/5,drain_mae=sum(errors['drain'])/5,
                                  fit_mae=sum(errors['fit'])/5,
                                  transfer_mae=sum(errors['transfer'])/5 if t=='B' else ''))
    BASE['write'](dest/'paired.csv',pairs)
    BASE['write'](dest/'predictions.csv',points)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
