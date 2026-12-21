"""Controlled event fences between SGD steps."""
from pathlib import Path
from runpy import run_path
import sys

CORE=run_path(str(Path(__file__).resolve().parents[2]/'02.357-ddp-rank-rotation/scripts/bench.py'))

LIMITS={'free':0,'one':1,'four':4}
CASES=['clean','beforerotate','beforefirst','beforecenter','beforeend','beforehalf']


def schedule(case,i,rank):
    if case=='clean':
        return 0
    target={'beforerotate':rank,'beforefirst':0,'beforecenter':8,
            'beforeend':15,'beforehalf':(rank//8)*8+4}
    return 8000 if i%16==target[case] else 0


if __name__=='__main__':
    CORE['run'](Path(sys.argv[1]),sys.argv[2],360,list(LIMITS),CASES,schedule,LIMITS)
