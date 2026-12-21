"""Controlled event fences between SGD steps."""
from pathlib import Path
from runpy import run_path
import sys

CORE=run_path(str(Path(__file__).resolve().parents[2]/'02.357-ddp-rank-rotation/scripts/bench.py'))

LIMITS={'free':0,'one':1,'two':2,'four':4}
CASES=['clean','before1','last1','before8','last8']


def schedule(case,i,rank):
    if rank or case=='clean':
        return 0
    return 1000 if case.endswith('1') else (8000 if i%8==4 else 0)


if __name__=='__main__':
    CORE['run'](Path(sys.argv[1]),sys.argv[2],358,list(LIMITS),CASES,schedule,LIMITS)
