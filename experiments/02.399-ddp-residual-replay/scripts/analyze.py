"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
CASES={f'{place}_{mode}':(place,'meter') for place in ['plain','head']
       for mode in ['current','clean','exact','larger']}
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
        results=[]
        for r in allrows:
            alloc=r['alloc']
            if len(alloc)!=(16 if place=='plain' else 24):
                raise ValueError('layer count')
            w=extra([e[:3] for e in alloc],start,width)
            if r['rank']%2:
                continue
            logical=2*heavy*width
            if min(min(e[3:]) for e in alloc[:16])<logical:
                raise ValueError('invalid activation allocation')
            relu,add=activation(alloc,place,logical)
            actual=(r['phases']['loss']-r['base'])/MIB
            if list(r['requested'])!=PHASES or r['reqbase']<=0:
                raise ValueError('request counters')
            req=(r['requested']['loss']-r['reqbase'])/MIB
            allocated,requested=r['diff']
            gap=(allocated-requested)/MIB
            if gap<0 or requested!=logical*2:
                raise ValueError('unexpected residual')
            err=actual-theory-w-relu-add
            results.append(dict(platform=pl,trial=t,case=c,rank=r['rank'],rep=r['rep'],theory=theory,
                                actual=actual,requested=req,weight=w,relu=relu,add=add,gap=gap,raw=err,error=err-4*gap))
        yield results


def activation(alloc,place,logical):
    idx=range(16) if place=='plain' else range(8,16)
    out=range(15) if place=='plain' else [3,*range(7,15)]
    return (sum(alloc[j][3]-logical for j in idx)/MIB,
            sum(alloc[j][4]-logical for j in out)/MIB)


def replay(root,dest,number,heavy):
    dest.mkdir(exist_ok=True,parents=True)
    groups=[rs for pl in 'hp' for t in 'AB' for rs in process(root,pl,t,number,CASES,1,5,True,heavy,1280)]
    summary=[]
    for rs in groups:
        summary.append(dict(platform=rs[0]['platform'],trial=rs[0]['trial'],case=rs[0]['case'],
                            theory=rs[0]['theory'],actual=mean(r['actual'] for r in rs),
                            req_mae=mean(abs(r['requested']-r['theory']) for r in rs),
                            weight=mean(r['weight'] for r in rs),relu=mean(r['relu'] for r in rs),
                            add=mean(r['add'] for r in rs),gap=mean(r['gap'] for r in rs),raw=mean(r['raw'] for r in rs),
                            mae=mean(abs(r['error']) for r in rs),
                            max_abs=max(abs(r['error']) for r in rs),
                            hits=sum(abs(r['error'])<=.01 for r in rs)))
    BASE['write'](dest/'summary.csv',summary)
    BASE['write'](dest/'paired.csv',[r for rs in groups for r in rs])


def main(dest):
    replay(ROOT,dest,399,6400)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
