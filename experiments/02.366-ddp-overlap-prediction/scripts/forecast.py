"""Freeze the queue predictions before collecting the independent windows."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
MODEL=run_path(str(ROOT.parent/'02.362-ddp-queue-model/scripts/analyze.py'))
LIMITS={'one':1,'two':2,'three':3}
CASES=['clean','before2','before4','before7','before10']


def schedule(case,i,rank):
    if rank or case=='clean' or i%7!=5:
        return 0
    return int(case[6:])*1000


def main(dest):
    dest.mkdir(parents=True,exist_ok=True)
    rows=[]
    for pl in 'hp':
        h,g=MODEL['fit'](pl)
        for m,k in LIMITS.items():
            for c in CASES[1:]:
                pauses=[[schedule(c,i,r) for r in range(16)] for i in range(28)]
                current=MODEL['predict'](h,g,k,pauses)
                overlap=sum(max(0,max(step)-(k-1)*g) for step in pauses)
                rows.append(dict(platform=pl,mode=m,case=c,h=h,g=g,estimate=overlap,
                                 previous=current['queue'],full=current['all_ranks']))
    MODEL['WRITE'](dest/'frozen.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
