"""Controlled placement and launch-order comparison using the common training harness."""
from pathlib import Path
from runpy import run_path
import sys

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.458-ddp-step-ledger/scripts/bench.py'))
POLICY={'a':('early',False),'b':('forward',False),'c':('backward',False),'d':('late',False)}
MODES=['loader','pin','keep1']+[m+code for m in POLICY for code in ('000','001')]
CASES={'fixed_'+m:('fixed',m) for m in MODES}


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=459,cases=CASES,policy=POLICY)
