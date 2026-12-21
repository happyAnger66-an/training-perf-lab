"""Replay DDP bucket experiment 469."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.468-ddp-bucket-pipeline/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,469,modes=('a001','e001','z001'),track=True)


if __name__=='__main__':
    main(ROOT/'reports')
