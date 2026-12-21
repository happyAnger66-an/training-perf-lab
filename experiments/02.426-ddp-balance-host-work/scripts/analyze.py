"""Replay full-rank timings, device counters and numerical checks."""
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median,mean
import sys

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
P=run_path(str(ROOT.parent/'02.392-ddp-prefix-budget/scripts/predict.py'))
CASES={f'heavy_{mode}':(pattern,'direct') for mode,pattern in
       [('pin','fixed'),('loader','fixed'),('fixed','fixed'),('reverse','reverse'),
        ('half','half'),('stripe','stripe'),('swing','swing'),('alternate','alternate'),
        ('cachedalt','alternate')]}


def layout(scheme,rank,i,cross):
    pattern,mode=scheme
    pair=rank%8
    reverse={'fixed':False,'reverse':True,'half':pair>=4,'stripe':pair%2,
             'swing':i%2,'alternate':(i+pair)%2}[pattern]
    side=(rank//8)^int(reverse)
    a=4096*side
    return [a,a+4096,0,7168,rank^8,mode]

R=run_path(str(ROOT.parent/'02.422-ddp-pinned-ring/scripts/analyze.py'))


def stats(r):
    mode=r['case'].split('_')[1]
    slots=0 if mode in ('pin','loader','cachedalt') else 2
    R['validate'](r['trace'],'slot2' if slots else 'loader',0)
    values=R['LIB']['stats'](r if slots else dict(r,case='heavy_loader'))
    return dict(values,joined_us=r['trace']['join_ns']/12000)


def process(root,pl,t,number,spec,steps,repeats,cross,layout=layout,width=1024,metrics=stats):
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
                    or r['cross']!=cross or r['verified']!=steps
                    or r['schedule']!=[layout(spec[c],rank,j,cross) for j in range(steps)]
                    or sum(r['buckets'])!=64*width**2 or not 0<r['base']<r['peak']):
                raise ValueError('invalid timing, shape or update')
            if r['pinned']!=192*2**20:
                raise ValueError('invalid source footprint')
            r['metrics']=metrics(r)
            samples[c,i].append(r)
            buckets.add(tuple(r['buckets']))
    if len(buckets)!=1 or any(len({r['pos'] for r in group})!=1 for group in samples.values()):
        raise ValueError('inconsistent bucket or order')
    wall={k:max(r['total'] for r in rs) for k,rs in samples.items()}
    for c in spec:
        rs=[r for i in range(repeats) for r in samples[c,i]]
        schedule=[r['schedule'] for r in samples[c,0]]
        volume=0
        per=[]
        for i in range(steps):
            for pair in range(8):
                left=pair if cross else pair*2
                right=pair+8 if cross else left+1
                if schedule[left][i][0]!=0:
                    left,right=right,left
                a,b,k,n,peer,m=schedule[left][i]
                x,y,l,n2,other,m2=schedule[right][i]
                if (peer,other,n,m,a,b,y)!=(right,left,n2,m2,0,x,8192) or not 4096<=b<=n<8192:
                    raise ValueError('inconsistent exchange')
                per.append((n-b)*6*width/(1<<20))
                volume+=per[-1]
        peak=max(r['peak']-r['base'] for r in rs)/(1<<20)
        name,mode=c.split('_',1)
        base=name+'_pin'
        def ratios(key):
            return [wall[key,i]/wall[c,i] for i in range(repeats)]
        speed=ratios(base)
        fields={k:median(r['metrics'][k] for r in rs) for k in rs[0]['metrics']}
        for side,block in zip(('left','right'),(range(8),range(8,16))):
            for key in ('work_us','fetch_us'):
                fields[side+'_'+key]=median(r['metrics'][key] for r in rs if r['rank'] in block)
        alt=name+'_'+mode.replace('keep','bg')
        fields['vs_bg']=median(ratios(alt)) if mode.startswith('keep') and alt in spec else ''
        fields['vs_fixed']=median(ratios('heavy_fixed'))
        fields['fixed_wins']=sum(v>1 for v in ratios('heavy_fixed'))
        fields['max_copy_us']=median(max(r['metrics']['work_us'] for r in samples[c,i]) for i in range(repeats))
        fields['left_MiB']=sum(42 if s[0]==0 else 6 for series in schedule[:8] for s in series)/steps
        yield dict(**fields,platform=pl,trial=t,case=c,step_us=median(wall[c,i] for i in range(repeats))/steps,
                   peak=peak,fits=int(peak<=360),total_MiB=volume/steps,max_pair_MiB=max(per),
                   prefix=max(v[2] for s in schedule for v in s),speed=median(speed),
                   wins=sum(x>1 for x in speed),vs_loader=median(ratios(name+'_loader')),

                   max_rel=f"{max(r['rel'] for r in rs):.5e}")


def replay(dest,root,number,cases,metrics=stats):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(root,pl,t,number,cases,12,7,True,layout,metrics=metrics)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if not r['case'].endswith('_pin')])

    return rows


def main(dest):
    return replay(dest,ROOT,426,CASES)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
