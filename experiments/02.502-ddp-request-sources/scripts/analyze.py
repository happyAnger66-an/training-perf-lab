"""Validate two input sources under empty gradient initialization."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.501-ddp-request-transfer/scripts/analyze.py'))


def main(dest):
    LIB['analyze'](ROOT,dest,502,'N',('loader','z001'))


if __name__=='__main__':
    main(ROOT/'reports')
