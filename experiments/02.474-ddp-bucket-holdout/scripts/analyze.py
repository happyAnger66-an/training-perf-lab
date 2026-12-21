"""Replay DDP bucket experiment 474."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.468-ddp-bucket-pipeline/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,474,groups={'b'+str(v):v for v in (25,32,60,64)},steps=36,repeats=5,
                   modes=('loader','e001','z001'),pairs=[('b25','b64'),('b32','b64'),
                   ('b60','b64'),('b32','b60'),('b25','b32'),('b25','b60')])


if __name__=='__main__':
    main(ROOT/'reports')
