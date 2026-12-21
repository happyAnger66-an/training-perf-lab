"""Transfer a two-piece allocation model to three and four microbatches."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.490-ddp-preserved-views/scripts/bench.py'))
SHAPES={'2e':(2048,2048),'2w':(2516,1580),'3e':(1408,1344,1344),'3w':(1984,1056,1056),
        '4e':(1024,)*4,'4w':(1792,768,768,768)}
GROUPS={'b25':25,**{'m'+shape+s:48 for shape in SHAPES for s in 'NZ'}}


def split(g):
    if g=='b25':
        return [(0,4096)]
    spans=[]
    i=0
    for length in SHAPES[g[1:-1]]:
        spans.append((i,i+length))
        i+=length
    assert i==4096
    return spans


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=494,groups=GROUPS,split=split,
               modes=('e001',),steps=12,repeats=7)
