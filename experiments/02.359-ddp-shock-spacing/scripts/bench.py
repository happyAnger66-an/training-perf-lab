"""Controlled event fences between SGD steps."""
from pathlib import Path
from runpy import run_path
import sys

CORE=run_path(str(Path(__file__).resolve().parents[2]/'02.357-ddp-rank-rotation/scripts/bench.py'))

LIMITS={'free':0,'one':1,'four':4}
CASES=['clean','before_first','before_even','before_cluster','before_late','before_last']


def schedule(case,i,rank):
    if rank or case=='clean':
        return 0
    pattern={'before_first':[0,1,2,3], 'before_even':[4,12,20,28],
             'before_cluster':[12,13,14,15], 'before_late':[28,29,30,31],
             'before_last':[7,15,23,31]}
    return 8000 if i in pattern[case] else 0


if __name__=='__main__':
    CORE['run'](Path(sys.argv[1]),sys.argv[2],359,list(LIMITS),CASES,schedule,LIMITS)
