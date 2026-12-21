"""Compare split updates and rank-wise peak allocations on the same staged inputs."""
from pathlib import Path
from runpy import run_path
from statistics import mean,median
import json
import math
import random

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
LEDGER=run_path(str(ROOT.parent/'02.458-ddp-step-ledger/scripts/analyze.py'))
GROUPS={'b25':25,'b48':48,'u48':48,'r48':48,'q48':48,'a48':48}
MODES=('loader','e001','z001')
SPLITS={'b':[[0,4096]],'u':[[0,1024],[1024,4096]],'r':[[1024,4096],[0,1024]],
        'q':[[0,2048],[2048,4096]],'a':[[0,2048],[2048,4096]]}
PAIRS=[('b25','b48'),('b48','u48'),('b48','r48'),('b48','q48'),('b48','a48'),
       ('r48','u48'),('a48','q48')]


def layout(cap):
    chunk=4*((cap+3)//4)
    return [min(chunk,64-i) for i in range(0,64,chunk)]


def validate(r,p,trial,seed,rank,rep,pos,case,cap,steps,track):
    group,m=case.split('_')
    if (r['rank'],r['world'],r['seed'],r['trial'],r['steps'],r['verified'],r['width'],
            r['cross'],r['rep'],r['pos'],r['case'],r['cap'])!=(
            rank,16,seed,trial,steps,steps,1024,True,rep,pos,case,cap):
        raise ValueError('wrong window')
    if not (0<=r['rel']<.0001 and 0<r['total']<math.inf and r['pinned']==192*2**20):
        raise ValueError('invalid update or duration')
    if r['buckets']!=[v*2**20 for v in layout(cap)]:
        raise ValueError('bucket mismatch')
    if r['schedule']!=[LEDGER['LIB']['LIB']['layout'](('fixed',m),rank,i,True) for i in range(steps)]:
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


def memory(r,spans=SPLITS):
    g=r['case'].split('_')[0]
    if r['spans']!=(spans(g) if callable(spans) else spans[g[0]]) or r['each']!=g.startswith('a'):
        raise ValueError('split contract')
    if not 0<=r['full']<.01 or not 0<r['base']<r['peak']:
        raise ValueError('invalid update or peak')
    return (r['peak']-r['base'])/2**20


def analyze(root,dest,n,groups=GROUPS,modes=MODES,track=False,steps=12,repeats=7,pairs=PAIRS,extra=None,spans=SPLITS):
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
                deltas=[memory(r,spans) for r in rows]
                slots[c].append(dict(wall=rows[slow]['total']/steps,peak_mib=max(deltas),low_mib=min(deltas),
                                     full_ppm=max(r['full'] for r in rows)*1e6,**values[slow]))
                windows.append(dict(p=p,trial=trial,case=c,rep=rep,pos=pos,rank=slow,
                                    rel_ppb=max(r['rel'] for r in rows)*1e9,**slots[c][-1]))
            for c in cases:
                summary.append(dict(p=p,trial=trial,case=c,**reduce_metrics(slots[c])))
            for m in modes:
                for a,b in pairs:
                    ref,test=a+'_'+m,b+'_'+m
                    ratios=[x['wall']/y['wall'] for x,y in zip(slots[ref],slots[test],strict=True)]
                    paired.append(dict(p=p,trial=trial,mode=m,ref=a,test=b,speed=median(ratios),
                                       saved_mib=median(x['peak_mib']-y['peak_mib'] for x,y in zip(slots[ref],slots[test])),
                                       wins=sum(x>1 for x in ratios),blocks=repeats,lo=min(ratios),hi=max(ratios)))
    for name,rows in [('windows',windows),('summary',summary),('paired',paired)]:
        BASE['write'](dest/(name+'.csv'),rows)


def main(dest):
    def check(r):
        if not r['view'] or not r['clear']:
            raise ValueError('expected view and set_to_none')
        return {}
    analyze(ROOT,dest,487,extra=check)


if __name__=='__main__':
    main(ROOT/'reports')
