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
CASES={f'{pattern}_{mode}':(pattern,'direct') for pattern in ('small','heavy')
       for mode in ('single','double','ahead','late')}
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


def intervals(ts):
    # Times are in microseconds relative to the first consumer marker.
    if len(ts)!=12 or not all(len(g)==5 and all(map(math.isfinite,g)) for g in ts):
        raise ValueError('incomplete timeline')
    data=[]
    for i,(start,end,wait,ready,done) in enumerate(ts):
        if start>end or wait>ready or ready>done or (i and wait<ts[i-1][4]):
            raise ValueError('invalid event order')
        if i:
            overlap=max(0,min(end,ts[i-1][4])-max(start,ts[i-1][3]))
            data.append((end-start,ready-wait,done-ready,overlap))
    return [mean(col) for col in zip(*data)]


def process(root,pl,t,number,spec,steps,repeats,cross,layout=plan,width=1024):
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
            r['times']=intervals(r['timeline'])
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
        base=name+'_single'
        def ratios(key):
            return [wall[key,i]/wall[c,i] for i in range(repeats)]
        speed=ratios(base)
        yield dict(platform=pl,trial=t,case=c,step_us=median(wall[c,i] for i in range(repeats))/steps,
                   **{key:median(r['times'][j] for r in rs) for j,key in enumerate(('producer_us','wait_us','train_us','overlap_us'))},
                   peak=peak,fits=int(peak<=360),total_MiB=volume/steps,max_pair_MiB=max(per),
                   prefix=max(v[2] for s in schedule for v in s),speed=median(speed),
                   wins=sum(x>1 for x in speed),vs_single=median(ratios(name+'_single')),
                   vs_double=median(ratios(name+'_double')),
                   max_rel=f"{max(r['rel'] for r in rs):.5e}")


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(ROOT,pl,t,414,CASES,12,7,True,layout)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if not r['case'].endswith('_single')])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
