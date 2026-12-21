"""Inspect gradient aliases across the first two updates."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.509-ddp-first-sync/scripts/bench.py'))


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],observe=True)
