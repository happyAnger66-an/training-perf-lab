"""Validate synchronized update traces, separating absolute and baseline-relative peaks."""
from pathlib import Path
from runpy import run_path
from statistics import median
import json

ROOT=Path(__file__).resolve().parents[1]
BASE=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
UNIT=2**20
CUTS=(1024,1536,2048,2304,2432,2496,2512,2516,2528,2560,2624,2816,3072)
PHASES=['start','zero','f0','b0','f1','b1','step']
COUNTERS=('allocated_bytes','requested_bytes','active_bytes','active','allocation','reserved_bytes')


def validate(v):
    for k in COUNTERS:
        if not 0<=v[k+'_current']<=v[k+'_peak']:
            raise ValueError('invalid allocator counters')
    if v['allocated_bytes_current']>v['active_bytes_current'] or v['active_bytes_current']>v['reserved_bytes_current']:
        raise ValueError('inconsistent active bytes')
    if v['stores'] not in ([],[4*UNIT]*16,[48*UNIT,16*UNIT]):
        raise ValueError('unexpected gradient stores')


def metrics(r):
    base=r['marks'][0]
    if [v['phase'] for v in r['marks']]!=PHASES*r['steps']:
        raise ValueError('wrong phase order')
    for v in r['marks']:
        validate(v)
    for i in range(r['steps']):
        seq=r['marks'][i*7:i*7+7]
        start,zero,f0,b0,f1,b1,finish=seq
        keep=r['policy']=='Z' and (i>0 or r['init']=='prime')
        final=2 if r['view'] else 16
        if [len(v['stores']) for v in seq]!=[
                final if i or keep else 0,final if keep else 0,final if keep else 0,
                final if keep else 16,final if keep else 16,final,final]:
            raise ValueError('gradient alias sequence')
        def peak(k):
            return max(v[k+'_peak'] for v in seq)
        def delta(k,ref=base):
            return (peak(k)-ref[k+'_current'])/UNIT
        yield dict(step=i+1,stores=len(b0['stores']),zero=len(zero['stores']),
                   start=start['allocated_bytes_current']/UNIT,base=base['allocated_bytes_current']/UNIT,
                   blocks=start['active_current'],absolute=peak('allocated_bytes')/UNIT,
                   allocated=delta('allocated_bytes'),requested=delta('requested_bytes'),
                   active=delta('active_bytes'),step_delta=delta('allocated_bytes',start),
                   zero_delta=delta('allocated_bytes',zero),reserved=peak('reserved_bytes')/UNIT,
                   negative=sum(v['allocated_bytes_current']<base['allocated_bytes_current'] for v in seq),
                   minimum=min(v['allocated_bytes_current']-base['allocated_bytes_current'] for v in seq)/UNIT,
                   before_second=(b0['allocated_bytes_current']-base['allocated_bytes_current'])/UNIT,
                   forward1=(f0['allocated_bytes_peak']-base['allocated_bytes_current'])/UNIT,
                   forward2=(f1['allocated_bytes_peak']-base['allocated_bytes_current'])/UNIT)


def analyze(root,dest,seed=497,cuts=CUTS,repeats=2,view=True,init='prime',policies='NZ'):
    dest.mkdir(exist_ok=True,parents=True)
    summary,paired,drift,windows=[],[],[],[]
    for p in 'hp':
        for t in 'AB':
            folder=root/'data'/p/('28'+t)
            BASE['verify_state'](folder,p,2,8)
            order=[(c,s) for c in cuts for s in policies]
            if t=='B':
                order.reverse()
            schedule=[]
            for rep in range(repeats):
                schedule.extend((rep,c,s) for c,s in order)
                order.reverse()
            groups={(c,s,i):[] for c in cuts for s in policies for i in (1,2,3)}
            for rank in range(16):
                f=folder/f'rank-{rank:02}.jsonl'
                neg=0
                low=0
                for (rep,c,s),r in zip(schedule,map(json.loads,f.read_text().splitlines()),strict=True):
                    if (r['seed'],r['trial'],r['world'],r['rank'],r['rep'],r['steps'],r['view'],
                            r['cut'],r['policy'],r['init'],r['buckets'])!=(
                            seed+1000*(t=='B'),t,16,rank,rep,3,view,c,s,init,[48*UNIT,16*UNIT]):
                        raise ValueError('trace mismatch')
                    if not 0<=r['full']<.01:
                        raise ValueError('update mismatch')
                    for x in metrics(r):
                        neg+=x['negative']
                        low=min(low,x['minimum'])
                        groups[c,s,x['step']].append(x)
                drift.append(dict(p=p,trial=t,rank=rank,negative=neg,phases=len(schedule)*21,minimum=low))
            for c in cuts:
                by={}
                for s in policies:
                    for i in (1,2,3):
                        records=groups[c,s,i]
                        av={k:median(x[k] for x in records) for k in records[0]}
                        windows.append(dict(p=p,trial=t,cut=c,policy=s,**av,
                                            max_alloc=max(x['allocated'] for x in records)))
                    values=[x for i in (2,3) for x in groups[c,s,i]]
                    exp=30+max(c*70/1024,(4096-c)*70/1024+64*(s=='N'))
                    by[s]={k:median(x[k] for x in values) for k in
                           ('base','absolute','allocated','requested','active','reserved','before_second','blocks')}
                    summary.append(dict(p=p,trial=t,cut=c,policy=s,forecast=exp,**by[s],
                                        first=median(x['allocated'] for x in groups[c,s,1]),
                                        maximum=max(x['allocated'] for x in values),
                                        req_error=by[s]['requested']-exp,alloc_error=by[s]['allocated']-exp))
                if policies=='NZ':
                    paired.append(dict(p=p,trial=t,cut=c,**{k:by['N'][k]-by['Z'][k] for k in by['N']}))
    for name,items in [('summary',summary),('paired',paired),('drift',drift),('steps',windows)]:
        if items:
            BASE['write'](dest/(name+'.csv'),items)


def main(dest):
    analyze(ROOT,dest,496,(2048,),3,True,'empty')


if __name__=='__main__':
    main(ROOT/'reports')
