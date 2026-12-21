"""Replay DDP bucket experiment 479."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.478-ddp-bucket-rows/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,479,groups={'b25':25,'b48':48,'b64':64,'v32':32,'v48':48,'v60':60,'v64':64},
                   track=True,pairs=[('b64','b48'),('v64','v48'),('b48','v48'),('b64','v64'),
                                     ('v32','v48'),('v60','v48')])


if __name__=='__main__':
    main(ROOT/'reports')
