"""Controlled event fences between SGD steps."""
from pathlib import Path
from runpy import run_path
import sys

CORE=run_path(str(Path(__file__).resolve().parents[2]/'02.357-ddp-rank-rotation/scripts/bench.py'))

LIMITS={'one':1,'two':2,'three':3}
CASES=['clean','before2','before4','before7','before10']


def schedule(case,i,rank):
    if rank or case=='clean' or i%7!=5:
        return 0
    return int(case[6:])*1000


if __name__=='__main__':
    CORE['run'](Path(sys.argv[1]),sys.argv[2],366,list(LIMITS),CASES,schedule,LIMITS,28)
