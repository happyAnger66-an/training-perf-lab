"""Bucket-ready and callback events with two input policies."""
from pathlib import Path
from runpy import run_path

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.470-ddp-hook-controls/scripts/bench.py'))
GROUPS={'b25':25,'v32':32,'v48':48,'v60':60,'v64':64}
MODES=('e001','z001')


if __name__=='__main__':
    LIB['run'](473,GROUPS,MODES)
