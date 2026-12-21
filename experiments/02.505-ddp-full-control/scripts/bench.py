"""Frozen cross-run validation of staged two-microbatch DDP updates."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.501-ddp-request-transfer/scripts/bench.py'))
CUTS=(2048,2432,2516,2528,2560,2624)
GROUPS={'b25':25,**{f'm{c}{s}':48 for c in CUTS for s in 'NZ'}}


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=504,groups=GROUPS)
