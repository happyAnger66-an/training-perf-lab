"""Vary CPU prequeueing independently of the GPU issue point."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.461-ddp-first-issue/scripts/bench.py'))
POLICY={'a':('early',True),'d':('late',True),'z':('late',True)}
CODES=('000','001')
ADVANCE=('z',)
STEPS=36
REPEATS=5


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=464,policy=POLICY,codes=CODES,
               advance=ADVANCE,steps=STEPS,repeats=REPEATS)
