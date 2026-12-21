"""Repeat the same checks with cyclic collection controlled."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.489-ddp-grad-lifetime/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,493)


if __name__=='__main__':
    main(ROOT/'reports')
