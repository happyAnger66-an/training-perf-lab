"""Replay DDP bucket experiment 477."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.468-ddp-bucket-pipeline/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,477,groups={'b'+str(v):v for v in (25,44,48,52,64)},steps=36,repeats=5,
                   modes=('loader','e001','z001'),pairs=[('b'+str(c),'b48') for c in (25,44,52,64)])


if __name__=='__main__':
    main(ROOT/'reports')
