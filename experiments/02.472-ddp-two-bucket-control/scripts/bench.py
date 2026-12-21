"""Additional cap targets, including three two-bucket layouts."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.468-ddp-bucket-pipeline/scripts/bench.py'))
CAPS=(25,8,32,48,60)
GROUPS={'b'+str(v):v for v in CAPS}
MODES=('loader','e001','z001')


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=472,groups=GROUPS,modes=MODES)
