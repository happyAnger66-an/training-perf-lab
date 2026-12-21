"""Replay all rank logs and compare matched window medians."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
CORE=run_path(str(ROOT.parent/'02.356-ddp-delay-window/scripts/analyze.py'))
MODES=['continuous']
CASES=['clean']+['before'+kind+str(ms) for ms in [4,8] for kind in ('fixed','pair','cross','rotate','aligned')]


def schedule(case,i,rank):
    if case=='clean':
        return 0
    kind=case[6:-1]
    selected={'fixed':rank==0,'pair':rank==i%2,'cross':rank==8*(i%2),
              'rotate':rank==i%16,'aligned':i%16==8}
    return int(case[-1])*1000 if selected[kind] else 0


def main(dest):
    rows=CORE['replay'](ROOT,dest,357,MODES,CASES,schedule,32,False)
    index={(r['platform'],r['trial'],r['mode'],r['case']):r for r in rows}
    for r in rows:
        p,t,m,c=[r[k] for k in ('platform','trial','mode','case')]
        ref='beforefixed'+c[-1] if c!='clean' else c
        r['vs_fixed']=index[p,t,m,ref]['wall']/r['wall']
    CORE['BASE']['write'](dest/'paired.csv',rows)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
