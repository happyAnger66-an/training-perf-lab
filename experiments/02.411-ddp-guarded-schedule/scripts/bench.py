"""Run real DDP with the 02.400 row exchange."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.400-ddp-row-redistribution/scripts/bench.py'))
SIZES=[4352,4160,6656,4320,5248,4416,4224,4480,4608,4096,4288,4736]
CASES={f'{pattern}_{mode}':(pattern,mode) for pattern in ('aligned','rotating')
       for mode in ('local','direct','logical_budget','guard_budget','early_budget')}
CASES['even_oracle']=('even','oracle')


def layout(scheme,rank,i,cross):
    pattern,mode=scheme
    pair=rank%8
    n=4096 if pattern=='even' else SIZES[(i+(pair if pattern=='rotating' else 0))%len(SIZES)]
    if mode.endswith('_budget'):
        cutoff={'guard_budget':4224,'early_budget':4160,'logical_budget':4448}[mode]
        mode='direct' if n>cutoff else 'local'
    return LIB['plan']((range(8),[n],mode),rank,i,cross)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=411,cases=CASES,cross=True,layout=layout)
