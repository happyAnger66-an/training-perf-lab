"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.400-ddp-row-redistribution/scripts/analyze.py'))


GROUPS={'one':[0],'four':[0,1,2,3],'all':list(range(8))}
CASES={f'{name}_{mode}':(pairs,[7168],mode) for name,pairs in GROUPS.items()
       for mode in ('local','direct','packed','serial')}
CASES['even_oracle']=([],[4096],'oracle')


def main(dest):
    LIB['replay'](ROOT,dest,401,CASES,cross=True)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
