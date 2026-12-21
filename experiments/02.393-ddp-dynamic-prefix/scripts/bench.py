"""Use the frozen local prefix policy with a continuous training window."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.392-ddp-prefix-budget/scripts/bench.py'))
SEQUENCES={'ordered':[4096,5120,6144,7168,7680],'mixed':[7168,4096,7680,5120,6144]}
CASES={f'{name}_{k}':(sizes,k) for name,sizes in SEQUENCES.items() for k in (0,8,12,16,'local','uniform')}


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=393,cases=CASES,steps=15,repeats=7)
