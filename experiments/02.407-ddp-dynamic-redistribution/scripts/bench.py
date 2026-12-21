"""Run real DDP with the 02.400 row exchange."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.400-ddp-row-redistribution/scripts/bench.py'))
SIZES=[4096,4224,4352,4480,5120,7168]
CASES={f'{pattern}_{mode}':(pattern,mode) for pattern in ('aligned','rotating')
       for mode in ('local','direct','budget','large')}
CASES['even_oracle']=('even','oracle')


def layout(scheme,rank,i,cross):
    pattern,mode=scheme
    pair=rank%8
    n=4096 if pattern=='even' else SIZES[(i+(pair if pattern=='rotating' else 0))%len(SIZES)]
    if mode=='budget':
        mode='direct' if n>=4480 else 'local'
    if mode=='large':
        mode='direct' if n>=5120 else 'local'
    return LIB['plan']((range(8),[n],mode),rank,i,cross)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=407,cases=CASES,cross=True,layout=layout)
