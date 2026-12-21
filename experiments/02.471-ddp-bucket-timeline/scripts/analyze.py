"""Replay DDP bucket experiment 471."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.470-ddp-hook-controls/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,471,groups={'b25':25,'v4':4,'v16':16,'v25':25,'v64':64},
                   modes=('a001','e001','z001'),track=True,extra=LIB['timeline'],
                   pairs=[('b25','v25'),('v25','v4'),('v25','v16'),('v25','v64')])


if __name__=='__main__':
    main(ROOT/'reports')
