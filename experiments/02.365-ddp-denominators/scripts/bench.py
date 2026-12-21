"""Check effective token weighting under unequal local minibatches."""
from pathlib import Path
from runpy import run_path
import sys

CORE=run_path(str(Path(__file__).resolve().parents[2]/'02.364-ddp-unequal-accum/scripts/bench.py'))
STEPS=16
REPEATS=7
CASES={'full':('balanced','full','global')}
for layout in ['fixed','swap','mixed']:
    for norm in ['global','local','micro']:
        CASES[layout+'_'+norm]=(layout,'last',norm)


def split(layout,j):
    return {'balanced':[2048,2048],'fixed':[3584,3584],
            'swap':[3584,512],'mixed':[3584,2048]}[layout][j]


if __name__=='__main__':
    CORE['run'](Path(sys.argv[1]),sys.argv[2],365,CASES,split)
