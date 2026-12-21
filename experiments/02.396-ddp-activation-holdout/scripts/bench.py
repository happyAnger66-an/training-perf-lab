"""Activation byte attribution on a non-integral MiB holdout."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.395-ddp-activation-ledger/scripts/bench.py'))


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=396,heavy=6400)
