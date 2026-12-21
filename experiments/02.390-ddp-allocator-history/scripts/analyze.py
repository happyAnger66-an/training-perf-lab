"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.389-ddp-weight-ledger/scripts/analyze.py'))


CASES={f'{place}_{mode}':(place,'meter') for place in ['plain','head']
       for mode in ['current','clean','exact','larger']}


def main(dest):
    LIB['replay'](ROOT,dest,390,spec=CASES,width=1536)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
