"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.442-ddp-host-ends/scripts/analyze.py'))
CYCLES={
    'fixed':(5203,4345,4942,5891,6012,7159,4287,5127,5403,5605,7027,4937),
    'ordered':(4287,4345,4942,4937,5203,5127,5403,5605,6012,5891,7027,7159),
    'plan':(5203,4345,4942,5891,7027,7159,6012,5605,5403,5127,4287,4937),
}

MODES=('loader','pin','keep1','cap2','parity','packed')
CASES={f'{p}_{m}':(p,m) for p in CYCLES for m in MODES}


def layout(scheme,rank,i,cross):
    n=CYCLES[scheme[0]][(rank%8+i)%12]
    side=(rank//8)^((rank+i)%2)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


def main(dest):
    rows=LIB['analyze'](dest,ROOT,447,layout,CASES)
    LIB['paired'](dest,[('fixed_'+m,'plan_'+m) for m in MODES],root=ROOT)
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
