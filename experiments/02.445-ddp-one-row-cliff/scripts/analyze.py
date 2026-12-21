"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.442-ddp-host-ends/scripts/analyze.py'))

MODES=('loader','pin','keep1','cap2','parity','packed')
CASES={f'{p}_{m}':(p,m) for p in ('fixed','below','above') for m in MODES}


def layout(scheme,rank,i,cross):
    n=(6899 if scheme[0]=='above' else 6898) if (rank+i)%2==0 else 4168
    side=(rank//8)^((rank+i)%2 if scheme[0]!='fixed' else 0)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


def main(dest):
    rows=LIB['analyze'](dest,ROOT,445,layout,CASES)
    LIB['paired'](dest,[('below_'+m,'above_'+m) for m in MODES],root=ROOT)
    return rows


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
