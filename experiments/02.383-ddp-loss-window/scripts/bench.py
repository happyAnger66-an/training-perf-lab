"""Run 02.382 without probes over continuous updates."""
from pathlib import Path
from runpy import run_path
import sys

PROBE=run_path(str(Path(__file__).resolve().parents[2]/'02.382-ddp-loss-lifetime/scripts/bench.py'))
CASES={k:v for k,v in PROBE['CASES'].items() if v[0]!='all'}


if __name__=='__main__':
    PROBE['LIB']['run'](Path(sys.argv[1]),sys.argv[2],number=383,cases=CASES,
                        loss_fn=PROBE['objective'],steps=12,repeats=7,trace=False)
