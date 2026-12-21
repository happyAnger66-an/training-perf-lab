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
SIZES=(7168,4352,6656,4608,6912,4096,6144,4352,7168,4480,6400,4224)
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate','greedy')
       for mode in ('loader','pin','cap2','slot2')}


def direction(policy,pair,i):
    if policy=='fixed':
        return 0
    if policy=='alternate':
        return (pair+i)%2
    if policy!='greedy':
        raise ValueError(policy)
    gap=0
    for j in range(i+1):
        reverse=int(gap>0) if gap else pair%2
        excess=SIZES[(j+pair)%12]-4096
        gap+=(-1 if reverse else 1)*excess
    return reverse


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    pair=rank%8
    n=SIZES[(i+pair)%12]
    a=4096*((rank//8)^direction(policy,pair,i))
    return [a,a+4096,0,n,rank^8,'direct']

R=run_path(str(ROOT.parent/'02.422-ddp-pinned-ring/scripts/analyze.py'))


def stats(r):
    mode=r['case'].split('_')[1]
    t=r['trace']
    bound=mode in ('slot2','cap2')
    if (t['cap'],t['slots'],t['joins'],t['submitted'])!=(
            2 if mode=='cap2' else 0,2 if mode=='slot2' else 0,10 if bound else 0,12 if bound else 0):
        raise ValueError('invalid reuse guard')
    if not t['reset'] or t['buffer_bytes']!=(84*2**20 if mode=='slot2' else 0):
        raise ValueError('host allocator')
    before=t['before']['active_bytes.current']
    extra=t['allocator']['active_bytes.peak']-before
    if extra<0:
        raise ValueError('negative increment')
    return dict(R['LIB']['stats'](r),joined_us=t['join_ns']/12000,extra=extra/2**20,baseline=before/2**20)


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
        ref='fixed_'+mode
        fields['vs_fixed']=median(ratios(ref))
        fields['fixed_wins']=sum(v>1 for v in ratios(ref))
        fields['vs_slot2']=median(ratios(name+'_slot2'))
        fields['vs_alternating']=median(ratios('alternate_'+mode))
        volumes=[[(s[3] if s[0]==0 else 8192-s[3])*6/1024 for s in series] for series in schedule]
        fields['worst_rank_MiB']=max(mean(v) for v in volumes)
        fields['two_step_MiB']=max(max(a+b for a,b in zip(v,v[1:])) for v in volumes)
        fields['worst_MiB']=max(r['metrics']['extra'] for r in rs)
        fields['maximum_rel']=max(r['rel'] for r in rs)
        fields['max_copy_us']=median(max(r['metrics']['work_us'] for r in samples[c,i]) for i in range(repeats))
        fields['left_MiB']=sum((s[3] if s[0]==0 else 8192-s[3])*6/1024 for series in schedule[:8] for s in series)/steps
        yield dict(**fields,platform=pl,trial=t,case=c,step_us=median(wall[c,i] for i in range(repeats))/steps,
                   peak=peak,fits=int(peak<=360),total_MiB=volume/steps,max_pair_MiB=max(per),
                   prefix=max(v[2] for s in schedule for v in s),speed=median(speed),
                   wins=sum(x>1 for x in speed),vs_loader=median(ratios(name+'_loader')),

                   max_rel=f"{max(r['rel'] for r in rs):.5e}")


def replay(dest,root,number,cases,metrics=stats,layout=layout):
    dest.mkdir(exist_ok=True,parents=True)
    rows=[r for pl in 'hp' for t in 'AB' for r in process(root,pl,t,number,cases,12,7,True,layout,metrics=metrics)]
    BASE['write'](dest/'summary.csv',rows)
    BASE['write'](dest/'paired.csv',[r for r in rows if not r['case'].endswith('_pin')])

    return rows


def main(dest):
    return replay(dest,ROOT,431,CASES)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
