"""Run real DDP with the 02.400 row exchange."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.400-ddp-row-redistribution/scripts/bench.py'))
SIZES=(4224,4352,4480,4608,5120,6144,7168,7680)
CASES={f'{n}_{mode}':(list(range(8)),[n],mode) for n in SIZES for mode in ('local','direct')}
CASES['even_oracle']=([],[4096],'oracle')


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=403,cases=CASES,steps=10,cross=True)
