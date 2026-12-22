"""Recheck the complete two-node window and the paired strategy comparisons."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.509-ddp-first-sync/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,number=513,steps=12,cuts=(2048,2432))


if __name__=='__main__':
    main(ROOT/'reports')
