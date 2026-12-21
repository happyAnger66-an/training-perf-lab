"""Run with the common 02.380 probe and model."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.380-ddp-loss-paths/scripts/bench.py'))


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=381,steps=16,repeats=7,trace=False)
