"""Uninstrumented staged DDP holdout for step-count scaling."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.509-ddp-first-sync/scripts/bench.py'))
CUTS=(2048,2432)
GROUPS={'b25':25,**{f'm{c}{s}':48 for c in CUTS for s in 'NZGE'}}


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=513,steps=48,groups=GROUPS)
