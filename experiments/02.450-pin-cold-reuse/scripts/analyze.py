"""Audit allocator growth and per-phase slowest-rank times."""
import json
from pathlib import Path
from runpy import run_path
from statistics import median
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
SIZES=(4,16,64,128)


def validate(r):
    if (not r['checked'] or min(r[k] for k in ('alloc','fill','dma'))<=0 or
            sum(r[k] for k in ('alloc','fill','dma'))!=r['elapsed']):
        raise ValueError('invalid timing')
    a,b=r['before']
    x,y=r['current']
    if not (0<=a<=b<=y and 0<=x<=y and x-a==(0 if r['mode']=='keep' else r['mib']*2**20)):
        raise ValueError('unexpected pinned memory')


def main(dest):
    dest.mkdir(exist_ok=True,parents=True)
    raw=[]
    summary=[]
    for p in 'hp':
        for t in 'AB':
            d=ROOT/'data'/p/('28'+t)
            LIB['verify_state'](d,p,2,8)
            sizes=SIZES if t=='A' else SIZES[::-1]
            by={(m,j):[] for m in sizes for j in range(15)}
            for rank in range(16):
                rows=list(map(json.loads,(d/f'rank-{rank:02}.jsonl').read_text().splitlines()))
                if len(rows)!=60:
                    raise ValueError('missing sample')
                for i,r in enumerate(rows):
                    m,j=sizes[i//15],i%15
                    mode='cold' if not j else 'keep' if j%2 else 'again'
                    if (r['rank'],r['trial'],r['world'],r['mib'],r['j'],r['mode'])!=(rank,t,16,m,j,mode):
                        raise ValueError('invalid order')
                    validate(r)
                    by[m,j].append(r)
            for m in sizes:
                for mode,indices in [('cold',[0]),('keep',range(1,15,2)),('again',range(2,15,2))]:
                    block=[]
                    for j in indices:
                        a=by[m,j]
                        block.append(dict(platform=p,trial=t,mib=m,mode=mode,j=j,
                                          grown=sum(r['current'][1]>r['before'][1] for r in a),
                                          **{k:max(r[k] for r in a)/1000 for k in ('alloc','fill','dma','elapsed')}))
                    raw+=block
                    summary.append(dict(platform=p,trial=t,mib=m,mode=mode,observations=len(block)*16,
                                        grown=sum(x['grown'] for x in block),
                                        **{k:median(x[k] for x in block) for k in ('alloc','fill','dma','elapsed')}))
    LIB['write'](dest/'summary.csv',summary)
    LIB['write'](dest/'paired.csv',raw)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
