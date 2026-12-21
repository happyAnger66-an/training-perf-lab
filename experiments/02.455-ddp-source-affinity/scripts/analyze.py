"""Compare paired CPU placement decisions under overlapped training."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.454-ddp-copy-affinity/scripts/analyze.py'))
MODES=['loader','pin','keep1','cap2']+['x'+m for m in LIB['AFF']['MODES']]
CASES={'fixed_'+m:('fixed',m) for m in MODES}


def main(dest):
    modes=LIB['AFF']['MODES']
    pairs=[('fixed_x'+m,'fixed_x'+m[:i]+'1'+m[i+1:])
           for i in range(3) for m in modes if m[i]=='0']
    pairs.append(('fixed_x000','fixed_x111'))
    LIB['analyze'](ROOT,455,dest,CASES,pairs)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
