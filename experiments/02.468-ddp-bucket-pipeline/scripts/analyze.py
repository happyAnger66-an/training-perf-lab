"""Validate full windows and compare equal input policies and randomized blocks."""
from pathlib import Path
from runpy import run_path
from statistics import mean,median
import json
import math
import random

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
LEDGER=run_path(str(ROOT.parent/'02.458-ddp-step-ledger/scripts/analyze.py'))
GROUPS={'b25':25,'b4':4,'b16':16,'b64':64}
MODES=('loader','a001','e001','z001')


def layout(cap):
    chunk=4*((cap+3)//4)
    return [min(chunk,64-i) for i in range(0,64,chunk)]


def validate(r,p,trial,seed,rank,rep,pos,case,cap,steps,track,*,world=16,cross=True,schedule_fn=None):
    group,m=case.split('_')
    if (r['rank'],r['world'],r['seed'],r['trial'],r['steps'],r['verified'],r['width'],
            r['cross'],r['rep'],r['pos'],r['case'],r['cap'])!=(
            rank,world,seed,trial,steps,steps,1024,cross,rep,pos,case,cap):
        raise ValueError('wrong window')
    if not (0<=r['rel']<.0001 and 0<r['total']<math.inf and r['pinned']==192*2**20):
        raise ValueError('invalid update or duration')
    if r['buckets']!=[v*2**20 for v in layout(cap)]:
        raise ValueError('bucket mismatch')
    if schedule_fn is None:
        schedule_fn=LEDGER['LIB']['LIB']['layout']
    if r['schedule']!=[schedule_fn(('fixed',m),rank,i,cross) for i in range(steps)]:
        raise ValueError('schedule mismatch')
    t=r['trace']
    LEDGER['LIB']['AFF']['check'](t,p,rank)
    stored=m!='loader'
    if (t['phase'],t['tracked'],'gpu' in t)!=(
            'late' if m[0] in 'dz' else 'early',track and stored,track and stored):
        raise ValueError('instrumentation mismatch')
    if (t['resident'],t['advanced'],t['joins'],t['submitted'],t['calls'],t['slots'],t['buffer_bytes'])!=(
            stored,steps-2 if m[0] in 'ez' else 0,(steps-2)*stored,steps*stored,
            steps*stored,2*stored,48*2**20*stored):
        raise ValueError('invalid producer')
    if (t['before']['active_bytes.current']!=288*2**20 or not t['reset'] or t['cap'] or
            any(len(t[k])!=steps or min(t[k])<=0 for k in ('fetch','submit'))):
        raise ValueError('invalid buffer state')
    if stored and (t['placement'],t['origin'],t['chosen'])!=('p'+m[2:],int(m[1]),t['cpus'][int(m[3])]):
        raise ValueError('wrong placement')
    if ('communication' in t)!=(group[0] in 'vh') or bool(t.get('communication'))!=(group[0]=='v'):
        raise ValueError('unexpected hook')
    return LEDGER['ledger'](r) if t['tracked'] else {}


def reduce_metrics(rows):
    return {k:median(r[k] for r in rows) for k in rows[0]}


def analyze(root,dest,n,groups=GROUPS,modes=MODES,track=False,steps=12,repeats=7,pairs=None,extra=None):
    dest.mkdir(exist_ok=True,parents=True)
    cases=[g+'_'+m for m in modes for g in groups]
    pairs=pairs or [('b25',g) for g in groups if g!='b25']
    windows,summary,paired=[],[],[]
    for p in 'hp':
        for trial in 'AB':
            folder=root/'data'/p/('28'+trial)
            BASE['verify_state'](folder,p,2,8)
            seed=n+(trial=='B')*1000
            order=[g+'_'+m for g in groups for m in modes]
            if trial=='B':
                order.reverse()
            rng=random.Random(seed)
            schedule=[]
            for rep in range(repeats):
                rng.shuffle(order)
                schedule.extend((rep,pos,c) for pos,c in enumerate(order))
            slots={c:[] for c in cases}
            ranks=[(folder/f'rank-{j:02}.jsonl').read_text().splitlines() for j in range(16)]
            for (rep,pos,c),lines in zip(schedule,zip(*ranks,strict=True),strict=True):
                group,m=c.split('_')
                rows=list(map(json.loads,lines))
                values=[]
                for rank,r in enumerate(rows):
                    stats=validate(r,p,trial,seed,rank,rep,pos,c,groups[group],steps,track)
                    if extra:
                        stats.update(extra(r))
                    values.append(stats)
                slow=max(range(16),key=lambda j:rows[j]['total'])
                slots[c].append(dict(wall=rows[slow]['total']/steps,**values[slow]))
                windows.append(dict(p=p,trial=trial,case=c,rep=rep,pos=pos,rank=slow,
                                    rel_ppb=max(r['rel'] for r in rows)*1e9,**slots[c][-1]))
            for c in cases:
                summary.append(dict(p=p,trial=trial,case=c,**reduce_metrics(slots[c])))
            for m in modes:
                for a,b in pairs:
                    ref,test=a+'_'+m,b+'_'+m
                    ratios=[x['wall']/y['wall'] for x,y in zip(slots[ref],slots[test],strict=True)]
                    paired.append(dict(p=p,trial=trial,mode=m,ref=a,test=b,speed=median(ratios),
                                       wins=sum(x>1 for x in ratios),blocks=repeats,lo=min(ratios),hi=max(ratios)))
    for name,rows in [('windows',windows),('summary',summary),('paired',paired)]:
        BASE['write'](dest/(name+'.csv'),rows)


def main(dest):
    analyze(ROOT,dest,468)


if __name__=='__main__':
    main(ROOT/'reports')
