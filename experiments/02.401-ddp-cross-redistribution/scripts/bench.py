"""Run real DDP with the 02.400 row exchange."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.400-ddp-row-redistribution/scripts/bench.py'))
GROUPS={'one':[0],'four':[0,1,2,3],'all':list(range(8))}
CASES={f'{name}_{mode}':(pairs,[7168],mode) for name,pairs in GROUPS.items()
       for mode in ('local','direct','packed','serial')}
CASES['even_oracle']=([],[4096],'oracle')


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=401,cases=CASES,cross=True)
