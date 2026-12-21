"""Use the frozen local prefix policy with a continuous training window."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.392-ddp-prefix-budget/scripts/bench.py'))
GROUPS={'one':[0],'node':[0,1,2,3],'spread':[0,1,4,5],'all':list(range(8))}
CASES={f'{name}_{k}':(pairs,k) for name,pairs in GROUPS.items() for k in (8,12,'local')}
CASES['even_0']=([],0)


def layout(scheme,rank,i):
    pairs,mode=scheme
    n=7168 if rank//2 in pairs else 4096
    return LIB['plan'](([n],mode),rank,i)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=394,cases=CASES,steps=12,repeats=7,layout=layout)
