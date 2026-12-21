"""Vary CPU prequeueing independently of the GPU issue point."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.461-ddp-first-issue/scripts/analyze.py'))
POLICY={'a':('early',False),'d':('late',False),'e':('early',False),'z':('late',False)}
CODES=('000','001')
ADVANCE=('e','z')
STEPS=36
REPEATS=5


def main(dest):
    LIB['analyze'](ROOT,dest,463,POLICY,CODES,ADVANCE,('ad','ae','dz','az'),STEPS,REPEATS)


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
