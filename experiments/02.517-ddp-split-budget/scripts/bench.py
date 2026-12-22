"""Search non-power-of-two microbatch counts under fixed peak budgets."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.515-ddp-selective-sync/scripts/bench.py'))
SHAPES={2:(2048,)*2,3:(1408,1344,1344),4:(1024,)*4,5:(832,)*4+(768,),
        6:(704,)*4+(640,)*2,7:(640,)+(576,)*6,8:(512,)*8}


def split(group):
    if group=='b25':
        return [(0,4096)]
    left=0
    spans=[]
    for n in SHAPES[int(group[1:-1])]:
        spans.append((left,left+n))
        left+=n
    assert left==4096
    return spans


if __name__=='__main__':
    groups={'b25':25,**{f'm{k}S':48 for k in SHAPES}}
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=517,groups=groups,split=split)
