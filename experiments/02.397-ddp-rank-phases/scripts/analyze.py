"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.392-ddp-prefix-budget/scripts/analyze.py'))


from statistics import median,mean
import json
import math

GROUPS={'one':[0],'all':list(range(8))}
CASES={f'{name}_{k}_{sync}':(pairs,k) for name,pairs in GROUPS.items()
       for k in (8,'local') for sync in ('ddp','deferred')}


def layout(scheme,rank,i):
    pairs,mode=scheme
    n=7168 if rank//2 in pairs else 4096
    return LIB['plan'](([n],mode),rank,i)


def role(rank,case):
    if rank//2 not in GROUPS[case.split('_')[0]]:
        return 'even'
    return 'light' if rank%2 else 'heavy'


def main(dest):
    rows=LIB['replay'](ROOT,dest,397,CASES,8,5,layout=layout,ref=lambda c:c.replace('_local_','_8_'))
    data={}
    for pl in 'hp':
        for t in 'AB':
            for rank in range(16):
                f=ROOT/'data'/pl/f'28{t}'/f'rank-{rank:02}.jsonl'
                for line in f.read_text().splitlines():
                    r=json.loads(line)
                    c=r['case']
                    es=r['events']
                    if (len(es)!=8 or any(len(e)!=4 or not all(0<=x<math.inf for x in e) for e in es)
                            or any(e[0]<=0 or e[1]<=0 for e in es)):
                        raise ValueError('invalid device interval')
                    v=[mean(e[i] for e in es) for i in range(4)]
                    key=(pl,t,c,role(rank,c),r['rep'])
                    data.setdefault(key,[]).append(v+[sum(v[:2]),sum(v)])
    phases=[]
    for r in rows:
        pl,t,c=r['platform'],r['trial'],r['case']
        for label in (['heavy','light','even'] if c.startswith('one') else ['heavy','light']):
            windows=[data[pl,t,c,label,i] for i in range(5)]
            vals=[median(median(v[k] for v in g) for g in windows) for k in range(6)]
            phases.append(dict(platform=pl,trial=t,case=c,role=label,ranks=len(windows[0]),
                               **dict(zip(['forward','backward','deferred','update','through_backward','total'],vals))))
    LIB['BASE']['write'](dest/'paired.csv',phases)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
