"""Replay all rank logs and compare matched window medians."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
CORE=run_path(str(ROOT.parent/'02.356-ddp-delay-window/scripts/analyze.py'))
LIMITS={'free':0,'one':1,'four':4}
CASES=['clean','beforerotate','beforefirst','beforecenter','beforeend','beforehalf']


def schedule(case,i,rank):
    if case=='clean':
        return 0
    target={'beforerotate':rank,'beforefirst':0,'beforecenter':8,
            'beforeend':15,'beforehalf':(rank//8)*8+4}
    return 8000 if i%16==target[case] else 0


def main(dest):
    rows=CORE['replay'](ROOT,dest,360,list(LIMITS),CASES,schedule,32,True)
    index={(r['platform'],r['trial'],r['mode'],r['case']):r for r in rows}
    for r in rows:
        p,t,m,c=[r[k] for k in ('platform','trial','mode','case')]
        r['vs_rotate']=index[p,t,m,'beforerotate']['wall']/r['wall']
    CORE['BASE']['write'](dest/'paired.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
