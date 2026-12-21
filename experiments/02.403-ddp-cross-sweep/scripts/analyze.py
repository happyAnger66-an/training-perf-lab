"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.400-ddp-row-redistribution/scripts/analyze.py'))


SIZES=(4224,4352,4480,4608,5120,6144,7168,7680)
CASES={f'{n}_{mode}':(list(range(8)),[n],mode) for n in SIZES for mode in ('local','direct')}
CASES['even_oracle']=([],[4096],'oracle')


def main(dest):
    LIB['replay'](ROOT,dest,403,CASES,steps=10,cross=True)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
