"""Instrument only the synchronized backward of two unequal microbatches."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[2]
LIB=run_path(str(ROOT/'02.480-ddp-microbatch-order/scripts/bench.py'))
HOOK=run_path(str(ROOT/'02.470-ddp-hook-controls/scripts/bench.py'))
GROUPS={'b25':25,**{k+str(v):v for v in (48,52,64) for k in ('vb','vs')}}


if __name__=='__main__':
    LIB['run'](number=481,groups=GROUPS,factory=HOOK['factory'])
