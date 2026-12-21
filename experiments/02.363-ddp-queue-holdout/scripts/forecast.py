"""Freeze the queue predictions before collecting the independent windows."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
MODEL=run_path(str(ROOT.parent/'02.362-ddp-queue-model/scripts/analyze.py'))
LIMITS={'free':0,'one':1,'two':2,'three':3,'four':4}
CASES=['clean','before3','before6','before12']


def schedule(case,i,rank):
    if rank or case=='clean' or i%6!=3:
        return 0
    return 1000*int(case[6:])


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pl in 'hp':
        h,g=MODEL['fit'](pl)
        for m,k in LIMITS.items():
            for c in CASES[1:]:
                pauses=[[schedule(c,i,r) for r in range(16)] for i in range(24)]
                pred=MODEL['predict'](h,g,k,pauses)
                rows.append(dict(platform=pl,mode=m,case=c,h=h,g=g,
                                 estimate=pred['queue'],full=pred['all_ranks']))
    MODEL['WRITE'](dest/'frozen.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
