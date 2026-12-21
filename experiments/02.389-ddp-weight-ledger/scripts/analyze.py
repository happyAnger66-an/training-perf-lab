"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
STEPS=1
REPEATS=5
CASES={f'{place}_{mode}':(place,mode) for place in ['plain','head']
       for mode in ['native','meter','saved']}
PREDICT=run_path(str(ROOT.parent/'02.384-ddp-peak-prediction/scripts/predict.py'))['predict']
MIB=1<<20


def extra(entries,start,width):
    if [x[0] for x in entries[:16]]!=list(range(16)):
        raise ValueError('cast order')
    size=2*width**2
    if any(a<size or q not in (0,size) for i,a,q in entries):
        raise ValueError('missing allocation or wrong request')
    return sum(a-size for _,a,_ in entries[start:16])/MIB


PHASES=['forward','loss','cast','block4','block3','block2','block1','sgd']


def peaks(rs):
    if any(list(r['phases'])!=PHASES or r['peak']!=max(r['phases'].values())
           or min(r['phases'].values())<=0 for r in rs):
        raise ValueError('phase mismatch')
    return {k:max(r['phases'][k]-r['base'] for r in rs)/(1<<20) for k in PHASES}


def process(root,pl,t,number,spec,steps,repeats,trace,heavy,width):
    folder=root/'data'/pl/f'28{t}'
    BASE['verify_state'](folder,pl,2,8)
    samples={(c,i):[] for c in spec for i in range(repeats)}
    buckets=set()
    for rank in range(16):
        rows=[json.loads(line) for line in (folder/f'rank-{rank:02}.jsonl').read_text().splitlines()]
        if len(rows)!=len(samples) or {(r['case'],r['rep']) for r in rows}!=samples.keys():
            raise ValueError('incomplete schedule')
        for index,r in enumerate(rows):
            c,i=r['case'],r['rep']
            if ((r['seed'],r['rank'],r['world'],r['trial'])!=(number if t=='A' else 1000+number,rank,16,t)
                    or not 0<=r['rel']<.001 or not 0<r['total']<math.inf or r['steps']!=steps
                    or (i,r['pos'])!=divmod(index,len(spec)) or r['width']!=width
                    or r['n']!=(heavy if rank%2==0 else 8192-heavy)
                    or sum(r['buckets'])!=64*width**2 or bool(r['phases'])!=trace
                    or not 0<r['base']<r['peak']):
                raise ValueError('invalid timing, shape or update')
            samples[c,i].append(r)
            buckets.add(tuple(r['buckets']))
    if len(buckets)!=1 or any(len({r['pos'] for r in group})!=1 for group in samples.values()):
        raise ValueError('inconsistent bucket or order')
    for c,(place,mode) in spec.items():
        start=1 if place=='plain' else 8
        theory=PREDICT(place,'square',heavy,width)['loss']
        allrows=[r for i in range(repeats) for r in samples[c,i]]
        peaks(allrows)
        rows=[r for r in allrows if r['rank']%2==0]
        excess=[]
        residual=[]
        requested=[]
        units=[]
        loss=[]
        for r in allrows:
            entries=r['alloc']
            if mode=='native' and entries:
                raise ValueError('native should be clean')
            if mode!='native':
                if len(entries)!=(16 if place=='plain' else 24):
                    raise ValueError('wrong layer count')
                surplus=extra(entries,start,width)
            if r['rank']%2:
                continue
            actual=(r['phases']['loss']-r['base'])/MIB
            loss.append(actual)
            if mode!='native':
                excess.append(surplus)
                residual.append(actual-theory-surplus)
                requested.extend(q for _,_,q in entries[start:16])
                units.extend(a for _,a,_ in entries[start:16])
        stats={}
        if excess:
            stats=dict(extra_min=min(excess),extra_med=median(excess),extra_max=max(excess),
                       per_min=min(units)/MIB,per_max=max(units)/MIB,
                       req_nonzero=sum(bool(x) for x in requested),casts=len(units),
                       corrected_mae=mean(map(abs,residual)),max_abs=max(map(abs,residual)),
                       hits=sum(abs(x)<=.01 for x in residual))
        yield dict(platform=pl,trial=t,case=c,theory=theory,loss_min=min(loss),
                   loss_med=median(loss),loss_max=max(loss),raw_mae=mean(abs(x-theory) for x in loss),
                   saved_min=min(r['saved'] for r in rows),saved_max=max(r['saved'] for r in rows),
                   max_rel=f"{max(r['rel'] for r in allrows):.5e}",
                   **{k:stats.get(k,'') for k in ('extra_min','extra_med','extra_max','per_min','per_max',
                      'req_nonzero','casts','corrected_mae','max_abs','hits')})


def replay(root,dest,number,spec=CASES,width=1536):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(root,pl,t,number,spec,1,5,True,6144,width)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if r['casts']!=''])
    return rows


def main(dest):
    replay(ROOT,dest,389)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
