"""Replay all rank logs and compare matched window medians."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
CORE=run_path(str(ROOT.parent/'02.356-ddp-delay-window/scripts/analyze.py'))
LIMITS={'free':0,'one':1,'four':4}
CASES=['clean','before_first','before_even','before_cluster','before_late','before_last']


def schedule(case,i,rank):
    if rank or case=='clean':
        return 0
    pattern={'before_first':[0,1,2,3], 'before_even':[4,12,20,28],
             'before_cluster':[12,13,14,15], 'before_late':[28,29,30,31],
             'before_last':[7,15,23,31]}
    return 8000 if i in pattern[case] else 0


def main(dest):
    rows=CORE['replay'](ROOT,dest,359,list(LIMITS),CASES,schedule,32,True)
    index={(r['platform'],r['trial'],r['mode'],r['case']):r for r in rows}
    for r in rows:
        p,t,m,c=[r[k] for k in ('platform','trial','mode','case')]
        r['vs_even']=index[p,t,m,'before_even']['wall']/r['wall']
    CORE['BASE']['write'](dest/'paired.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
