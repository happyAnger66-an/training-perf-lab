"""Replay DDP bucket experiment 472."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.468-ddp-bucket-pipeline/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,472,groups={'b'+str(v):v for v in (25,8,32,48,60)},
                   modes=('loader','e001','z001'),pairs=[('b32','b48'),('b32','b60'),('b60','b48'),
                   ('b25','b8'),('b25','b32'),('b25','b48'),('b25','b60')])


if __name__=='__main__':
    main(ROOT/'reports')
