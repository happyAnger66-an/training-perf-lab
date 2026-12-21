"""Reuse the placement and integrity checks on 8 MiB observations."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.452-host-affinity/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,8)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
