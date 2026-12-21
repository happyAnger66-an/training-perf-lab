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
CASES={f'heavy_{mode}':('heavy','direct') for mode in ('loader','pin','keep1','cap2','cap4')}

def layout(scheme,rank,i,cross):
    pattern,mode=scheme
    n={'small':4480,'heavy':7168,'mixed':(4352,4160,6656,4320,5248,4416,4224,4480,4608,4096,4288,4736)[(rank%8+i)%12]}[pattern]
    return plan((range(8),[n],mode),rank,i,cross)


def plan(scheme,rank,i,cross):
    pairs,sizes,mode=scheme
    side,pair=divmod(rank,8) if cross else (rank%2,rank//2)
    n=sizes[i%len(sizes)] if pair in pairs else 4096
    cut=n if mode=='local' else 4096
    a,b=(cut,8192) if side else (0,cut)
    return [a,b,P['choose'](b-a),n,rank^(8 if cross else 1),mode]


def stats(r):
    tr=r['trace']
    f,s=tr['fetch'],tr['submit']
    if (len(f)!=36 or len(s)!=36 or not all(0<x<math.inf for x in f+s)
            or not 0<tr['tail']<r['total']*1000 or not 0<=tr['work']<math.inf
            or sum(f+s)>r['total']*1000 or tr['calls']!=(0 if r['case'].endswith(('_pin','_loader')) else 36)):
        raise ValueError('invalid phase times')
    mode=r['case'].split('_')[1]
    k=int(mode[-1]) if mode.startswith('cap') else 0
    if (tr['cap'],tr['joins'],tr['submitted'])!=(k,36-k if k else 0,36 if k else 0):
        raise ValueError('bad credit ledger')
    if not tr['reset']:
        raise ValueError('missing allocator reset')
    extra=(tr['allocator']['active_bytes.peak']-tr['before']['active_bytes.current'])/2**20
    return dict(extra=extra,first_us=f[0]/1000,rest_us=mean(f[1:])/1000,fetch_us=mean(f)/1000,
                submit_us=mean(s)/1000,tail_us=tr['tail']/36000,work_us=tr['work']/36000)


def process(root,pl,t,number,spec,steps,repeats,cross,layout=plan,width=1024,metrics=stats):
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
                    or not 0<=r['rel']<.0001 or not 0<r['total']<math.inf or r['steps']!=steps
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
        fields['left_med']=median(r['metrics']['extra'] for r in rs if r['rank']<8)
        fields['left_max']=max(r['metrics']['extra'] for r in rs if r['rank']<8)
        fields['vs_keep1']=median(ratios('heavy_keep1'))
        yield dict(**fields,platform=pl,trial=t,case=c,step_us=median(wall[c,i] for i in range(repeats))/steps,
                   peak=peak,fits=int(peak<=360),total_MiB=volume/steps,max_pair_MiB=max(per),
                   prefix=max(v[2] for s in schedule for v in s),speed=median(speed),
                   wins=sum(x>1 for x in speed),vs_loader=median(ratios(name+'_loader')),

                   max_rel=f"{max(r['rel'] for r in rs):.5e}")


def replay(dest,root,number,cases,metrics=stats):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(root,pl,t,number,cases,36,5,True,layout,metrics=metrics)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if not r['case'].endswith('_pin')])

    return rows


def main(dest):
    return replay(dest,ROOT,429,CASES)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
