"""Verify the position, shape, index and last marker of every bucket callback."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.515-ddp-selective-sync/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,hooked=True)


if __name__=='__main__':
    main(ROOT/'reports')
