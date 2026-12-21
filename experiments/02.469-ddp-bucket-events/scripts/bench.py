"""Default reduction on the same bucket matrix with per-step device markers."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.468-ddp-bucket-pipeline/scripts/bench.py'))
MODES=('a001','e001','z001')


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=469,modes=MODES,track=True)
