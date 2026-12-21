"""Aggregate synchronized rank maxima, then compare one placement bit at a time."""
import json
from pathlib import Path
from runpy import run_path
from statistics import median
from itertools import product
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.316-multinode/scripts/analyze.py'))
MODES=[''.join(bits) for bits in product('01',repeat=3)]


def check(r,p,rank):
    local=rank%8
    group=int(local<4) if p=='p' else int(local>=4)
    expected=[(64 if p=='p' else 80)*(group^b)+35+3*local for b in (0,1)]
    if r['cpus']!=expected or r['nodes']!=(2 if p=='p' else 1):
        raise ValueError('placement mismatch')


def analyze(root,dest,size):
    dest.mkdir(exist_ok=True,parents=True)
    raw=[]
    summary=[]
    effects=[]
    for p in 'hp':
        for t in 'AB':
            folder=root/'data'/p/('28'+t)
            LIB['verify_state'](folder,p,2,8)
            by={(m,j):[] for m in MODES for j in range(9)}
            for rank in range(16):
                rows=list(map(json.loads,(folder/f'rank-{rank:02}.jsonl').read_text().splitlines()))
                if len(rows)!=72:
                    raise ValueError('missing samples')
                for i,r in enumerate(rows):
                    check(r,p,rank)
                    if ((r['rank'],r['trial'],r['world'],r['mib'],r['rep'],r['pos'])!=(rank,t,16,size,i//8,i%8)
                            or not r['checked'] or min(r['stage'],r['dma'])<=0 or r['stage']+r['dma']!=r['total']):
                        raise ValueError('invalid transfer')
                    case=''.join(str(r[k]) for k in ('src','pin','cpu'))
                    by[case,i//8].append(r)
            times={}
            for m in MODES:
                block=[]
                for j in range(9):
                    group=by[m,j]
                    if {r['rank'] for r in group}!=set(range(16)) or len({r['pos'] for r in group})!=1:
                        raise ValueError('missing or duplicate combination')
                    times[m,j]={k:max(r[k] for r in group)/1000 for k in ('stage','dma','total')}
                    block.append(dict(platform=p,trial=t,case='c'+m,rep=j,**times[m,j]))
                raw+=block
                summary.append(dict(platform=p,trial=t,case='c'+m,
                                    **{k:median(x[k] for x in block) for k in ('stage','dma','total')}))
            for idx,name in enumerate(('src','pin','cpu')):
                for k in ('stage','dma','total'):
                    ratios=[times[m[:idx]+'1'+m[idx+1:],j][k]/times[m,j][k]
                            for j in range(9) for m in MODES if m[idx]=='0']
                    effects.append(dict(platform=p,trial=t,factor=name,phase=k,one_over_zero=median(ratios),
                                        longer=sum(r>1 for r in ratios),n=len(ratios)))
    LIB['write'](dest/'summary.csv',summary)
    LIB['write'](dest/'paired.csv',raw)
    LIB['write'](dest/'effects.csv',effects)


def main(dest):
    analyze(ROOT,dest,64)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
