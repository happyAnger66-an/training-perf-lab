"""Replay an independent set of 16-rank training runs."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.380-ddp-loss-paths/scripts/analyze.py'))


CASES={f'{place}_{path}':(place,path) for place in ['plain','head','tail']
       for path in ['square','release','dot','manual','mse']}


def main(dest):
    LIB['replay'](ROOT,dest,383,spec=CASES,steps=12,repeats=7,trace=False)

if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
