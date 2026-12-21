"""Replay the measured configurations under the 02.458 time ledger."""
from pathlib import Path
from runpy import run_path
import sys

ROOT=Path(__file__).resolve().parents[1]
LIB=run_path(str(ROOT.parent/'02.458-ddp-step-ledger/scripts/analyze.py'))
POLICY={'a':('early',False),'b':('forward',False),'c':('backward',False),'d':('late',False)}
CODES=('000','001')


def main(dest):
    LIB['analyze'](ROOT,dest,459,POLICY,CODES,[('a'+c,k+c) for c in CODES for k in 'bcd'])


if __name__=='__main__':
    main(Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/'reports')
