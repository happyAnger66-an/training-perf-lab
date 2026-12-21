"""Check the frozen transfer forecast against complete training records."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.504-ddp-reduced-set/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,504,(2048,2432,2516,2528,2560,2624),'NZ')


if __name__=='__main__':
    main(ROOT/'reports')
