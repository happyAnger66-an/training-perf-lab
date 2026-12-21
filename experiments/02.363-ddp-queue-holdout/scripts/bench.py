"""Controlled event fences between SGD steps."""
from pathlib import Path
from runpy import run_path
import sys

CORE=run_path(str(Path(__file__).resolve().parents[2]/'02.357-ddp-rank-rotation/scripts/bench.py'))

LIMITS={'free':0,'one':1,'two':2,'three':3,'four':4}
CASES=['clean','before3','before6','before12']


def schedule(case,i,rank):
    if rank or case=='clean' or i%6!=3:
        return 0
    return 1000*int(case[6:])


if __name__=='__main__':
    CORE['run'](Path(sys.argv[1]),sys.argv[2],363,list(LIMITS),CASES,schedule,LIMITS,24)
