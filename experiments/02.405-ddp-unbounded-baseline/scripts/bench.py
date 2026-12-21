"""Run real DDP with the 02.400 row exchange."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.400-ddp-row-redistribution/scripts/bench.py'))
SIZES=(4352,4608,5120,6144,7168)
CASES={f'{n}_{mode}':(list(range(8)),[n],mode) for n in SIZES for mode in ('local','free','direct')}
CASES['even_oracle']=([],[4096],'oracle')


def layout(scheme,rank,i,cross):
    pairs,sizes,mode=scheme
    if mode!='free':
        return LIB['plan'](scheme,rank,i,cross)
    spec=LIB['plan']((pairs,sizes,'local'),rank,i,cross)
    spec[2]=0
    return spec


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=405,cases=CASES,steps=10,cross=True,layout=layout)
