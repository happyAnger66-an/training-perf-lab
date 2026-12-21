"""Long-window validation of one, two and three buckets."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.468-ddp-bucket-pipeline/scripts/bench.py'))
CAPS=(25,32,60,64)
GROUPS={'b'+str(v):v for v in CAPS}
MODES=('loader','e001','z001')


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=474,steps=36,repeats=5,groups=GROUPS,modes=MODES)
