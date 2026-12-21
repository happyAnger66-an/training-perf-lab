"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.392-ddp-prefix-budget/scripts/analyze.py'))


GROUPS={'one':[0],'node':[0,1,2,3],'spread':[0,1,4,5],'all':list(range(8))}
CASES={f'{name}_{k}':(pairs,k) for name,pairs in GROUPS.items() for k in (8,12,'local')}
CASES['even_0']=([],0)


def layout(scheme,rank,i):
    pairs,mode=scheme
    n=7168 if rank//2 in pairs else 4096
    return LIB['plan'](([n],mode),rank,i)


def main(dest):
    rows=LIB['replay'](ROOT,dest,394,CASES,12,7,layout=layout,
                       ref=lambda c:'even_0' if c=='even_0' else c.split('_')[0]+'_8')
    LIB['BASE']['write'](dest/'paired.csv',[r for r in rows if r['case'].endswith(('local','8'))])

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
