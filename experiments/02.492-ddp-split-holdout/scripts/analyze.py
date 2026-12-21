"""Replay DDP bucket experiment 492."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.491-ddp-split-sweep/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,492,cuts=(2048,2432,2496,2512,2516,2528,2560,2624),
                   policies='N',modes=('loader','z001'))


if __name__=='__main__':
    main(ROOT/'reports')
