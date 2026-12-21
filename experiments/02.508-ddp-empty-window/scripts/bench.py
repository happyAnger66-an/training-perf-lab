"""Change only the gradient state at the start of measurement."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.507-ddp-shared-model/scripts/bench.py'))


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],empty=True)
