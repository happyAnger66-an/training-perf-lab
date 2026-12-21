"""Replay DDP bucket experiment 498."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.496-ddp-one-model/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,497,view=False)


if __name__=='__main__':
    main(ROOT/'reports')
