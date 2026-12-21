"""Test whether completion waits and active-byte decrements coincide."""
from pathlib import Path
from runpy import run_path
from statistics import median
import sys
import json

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.430-ddp-host-policy/scripts/analyze.py'))
SIZES=(7168,4352,6656,4608,6912,4096,6144,4352,7168,4480,6400,4224)
CASES={f'fixed_{mode}':('greedy',mode) for mode in
       ('loader','pin','keep1','cap2','trace','padded','slot2')}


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


def validate(trace):
    rows=trace['records']
    if len(rows)!=12 or any(len(row)!=4 for row in rows):
        raise ValueError('missing snapshots')
    return [b-a for a,b,x,y in rows[2:]]


def stats(r):
    mode=r['case'].split('_')[1]
    if mode in ('trace','padded'):
        validate(r['trace'])
        return LIB['stats'](dict(r,case='fixed_cap2'))
    return LIB['stats'](r)


def main(dest):
    rows=LIB['replay'](dest,ROOT,436,CASES,layout=layout,metrics=stats)
    out=[]
    for p in 'hp':
        for t in 'AB':
            groups={c:[] for c in CASES}
            for f in (ROOT/'data'/p/('28'+t)).glob('rank-*.jsonl'):
                for r in map(json.loads,f.read_text().splitlines()):
                    groups[r['case']].append(r)
            for c in ('fixed_trace','fixed_padded'):
                deltas=[]
                after=[]
                for r in groups[c]:
                    tr=r['trace']
                    deltas.extend(validate(tr))
                    after.extend(y/2**20 for a,b,x,y in tr['records'])
                def wall(key,i):
                    return max(r['total'] for r in groups[key] if r['rep']==i)
                ratios=[wall('fixed_cap2',i)/wall(c,i) for i in range(7)]
                out.append(dict(platform=p,trial=t,case=c,waits=len(deltas),
                                unchanged=deltas.count(0),decreased=sum(v<0 for v in deltas),
                                after_pair_max=max(after),vs_cap2=median(ratios),
                                max_peak=max(stats(r)['extra'] for r in groups[c])))
    LIB['BASE']['write'](dest/'snapshots.csv',out)
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
