"""Independent validation across resident and late-refill staged sources."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.501-ddp-request-transfer/scripts/bench.py'))


if __name__=='__main__':
    groups={'b25':25,**{f'm{c}N':48 for c in LIB['CUTS']}}
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=502,groups=groups,modes=('loader','z001'))
