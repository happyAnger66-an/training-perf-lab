"""Reconstruct minimum row capacities, compare pinned memory and paired windows."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.430-ddp-host-policy/scripts/analyze.py'))
CUSTOM=('plain','parity','ends','packed')
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate')
       for mode in ('loader','pin','keep1','cap2',*CUSTOM)}


def capacities(mode,s):
    if mode=='parity':
        return [max(s[::2]),max(s[1::2])]
    if mode=='plain':
        return [max(s)]*2
    if mode in ('ends','packed'):
        return [max(sum(s[i:i+2]) for i in range(len(s)-1))]
    return []


def metrics(r):
    mode=r['case'].split('_')[1]
    t=r['trace']
    bound=mode in (*CUSTOM,'cap2')
    if (t['cap'],t['slots'],t['joins'],t['submitted'])!=(
            2 if mode=='cap2' else 0,2 if mode in CUSTOM else 0,10 if bound else 0,12 if bound else 0):
        raise ValueError('invalid reuse guard')
    caps=capacities(mode,[s[3] if not s[0] else 8192-s[3] for s in r['schedule']])
    if not t['reset'] or t['capacity']!=caps or t['buffer_bytes']!=sum(caps)*6144:
        raise ValueError('invalid allocation')
    before=t['before']['active_bytes.current']
    extra=t['allocator']['active_bytes.peak']-before
    if before<r['pinned'] or extra<0 or extra+before-r['pinned']<t['buffer_bytes']:
        raise ValueError('short allocation')
    return dict(LIB['R']['LIB']['stats'](r),joined_us=t['join_ns']/12000,extra=extra/2**20,
                logical=t['buffer_bytes']/2**20,baseline=before/2**20)


def paired(dest,groups,steps=12,reps=7,platforms='hp',root=ROOT):
    import json
    from statistics import median
    out=[]
    for p in platforms:
        for t in 'AB':
            wall={}
            for f in (root/'data'/p/('28'+t)).glob('rank-*.jsonl'):
                for r in map(json.loads,f.read_text().splitlines()):
                    key=(r['case'],r['rep'])
                    wall[key]=max(wall.get(key,0),r['total']/steps)
            for ref,case in groups:
                ratios=[wall[ref,i]/wall[case,i] for i in range(reps)]
                out.append(dict(platform=p,trial=t,base=ref,case=case,speed=median(ratios),
                                wins=sum(v>1 for v in ratios),low=min(ratios),high=max(ratios)))
    LIB['BASE']['write'](dest/'contrast.csv',out)



def audit(dest,root,cases):
    import json
    out=[]
    for p in 'hp':
        for t in 'AB':
            by={k:[] for k in cases}
            for f in (root/'data'/p/('28'+t)).glob('rank-*.jsonl'):
                for r in map(json.loads,f.read_text().splitlines()):
                    tr=r['trace']
                    start=tr['before']['active_bytes.current']-r['pinned']
                    peak=tr['allocator']['active_bytes.peak']-r['pinned']
                    logical=tr['buffer_bytes']
                    if start<0 or peak<max(start,logical):
                        raise ValueError('impossible peak')
                    by[r['case']].append((start,peak,logical))
            for c,values in by.items():
                clean=[peak for base,peak,_ in values if not base]
                if not clean:
                    raise ValueError('no clean baseline')
                out.append(dict(platform=p,trial=t,case=c,n=len(values),carry=len(values)-len(clean),
                                short_delta=sum(b-a<v for a,b,v in values),
                                requested=max(v for a,b,v in values)/2**20,
                                clean_max=max(clean)/2**20,all_max=max(b for a,b,v in values)/2**20))
    LIB['BASE']['write'](dest/'allocator.csv',out)


def analyze(dest,root,n,layout,cases=CASES,check=metrics):
    rows=LIB['replay'](dest,root,n,cases,check,layout)
    audit(dest,root,cases)
    pairs=[(k.split('_')[0]+'_cap2',k) for k in cases if k.split('_')[1] in CUSTOM]
    paired(dest,pairs,root=root)
    return rows


def main(dest):
    return analyze(dest,ROOT,442,LIB['layout'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
