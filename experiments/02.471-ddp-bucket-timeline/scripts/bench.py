"""Bucket-ready and callback events with three input policies."""
from pathlib import Path
from runpy import run_path

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.470-ddp-hook-controls/scripts/bench.py'))
GROUPS={'b25':25,'v4':4,'v16':16,'v25':25,'v64':64}
MODES=('a001','e001','z001')


if __name__=='__main__':
    LIB['run'](471,GROUPS,MODES)
