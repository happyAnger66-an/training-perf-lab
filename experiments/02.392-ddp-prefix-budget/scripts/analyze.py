"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
P=run_path(str(ROOT/'scripts/predict.py'))
CASES={f'{n}_{k}':([n],k) for n in P['SHAPES'] for k in P['PREFIXES']}


def plan(scheme,rank,i):
    sizes,mode=scheme
    n=sizes[i%len(sizes)]
    a,b=(0,n) if rank%2==0 else (n,8192)
    if mode=='local':
        mode=P['choose'](b-a)
    elif mode=='uniform':
        mode=P['choose'](n)
    return [a,b,mode]


def process(root,pl,t,number,spec,steps,repeats,layout=plan,ref=None,width=1024,budget=360):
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
                    or not 0<=r['rel']<.02 or not 0<r['total']<math.inf or r['steps']!=steps
                    or (i,r['pos'])!=divmod(index,len(spec)) or r['width']!=width
                    or r['schedule']!=[layout(spec[c],rank,j) for j in range(steps)]
                    or sum(r['buckets'])!=64*width**2 or not 0<r['base']<r['peak']):
                raise ValueError('invalid timing, shape or update')
            samples[c,i].append(r)
            buckets.add(tuple(r['buckets']))
    if len(buckets)!=1 or any(len({r['pos'] for r in group})!=1 for group in samples.values()):
        raise ValueError('inconsistent bucket or order')
    wall={k:max(r['total'] for r in rs) for k,rs in samples.items()}
    for c in spec:
        rs=[r for i in range(repeats) for r in samples[c,i]]
        schedule=[r['schedule'] for r in samples[c,0]]
        for i in range(steps):
            for j in range(0,16,2):
                a,b,_=schedule[j][i]
                x,y,_=schedule[j+1][i]
                if not (a==0 and b==x and y==8192 and 0<b<8192):
                    raise ValueError('row gap or overlap')
        work=sum((b-a)*k for s in schedule for a,b,k in s)/steps
        pred=max(P['estimate'](b-a,k,width) for s in schedule for a,b,k in s)
        peak=max(r['peak']-r['base'] for r in rs)/(1<<20)
        stats={}
        if ref:
            base=ref(c)
            ratios=[wall[base,i]/wall[c,i] for i in range(repeats)]
            stats=dict(step_us=median(wall[c,i] for i in range(repeats))/steps,
                       baseline=base,speed=median(ratios),wins=sum(x>1 for x in ratios),
                       vs12=median(wall[c.split('_')[0]+'_12',i]/wall[c,i] for i in range(repeats))
                       if c.split('_')[0]+'_12' in spec else '')
        yield dict(platform=pl,trial=t,case=c,estimate=pred,peak=peak,error=peak-pred,
                   fits=int(peak<=budget),work=work,max_rel=f"{max(r['rel'] for r in rs):.5e}",**stats)


def replay(root,dest,number,cases,steps,repeats,**kw):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(root,pl,t,number,cases,steps,repeats,**kw)]
    BASE['write'](dest/'summary.csv',rows)
    return rows


def main(dest):
    rows=replay(ROOT,dest,392,CASES,1,5)
    pairs=[]
    for pl in 'hp':
        for t in 'AB':
            for n in P['SHAPES']:
                group=[r for r in rows if r['platform']==pl and r['trial']==t and r['case'].startswith(str(n)+'_')]
                k=P['choose'](n)
                chosen=next(r for r in group if r['case']==f'{n}_{k}')
                actual=min((int(r['case'].split('_')[-1]) for r in group if r['fits']),default=None)
                pairs.append(dict(platform=pl,trial=t,n=n,predicted=k,actual=actual,
                                  peak=chosen['peak'],fits=chosen['fits'],mae=mean(abs(r['error']) for r in group)))
    BASE['write'](dest/'paired.csv',pairs)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
