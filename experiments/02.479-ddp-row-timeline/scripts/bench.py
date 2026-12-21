"""First bucket arrival versus final readiness across batch sizes."""
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[2]
LIB=run_path(str(ROOT/'02.478-ddp-bucket-rows/scripts/bench.py'))
HOOK=run_path(str(ROOT/'02.470-ddp-hook-controls/scripts/bench.py'))
GROUPS={'b25':25,'b48':48,'b64':64,'v32':32,'v48':48,'v60':60,'v64':64}


if __name__=='__main__':
    LIB['run'](number=479,groups=GROUPS,factory=HOOK['factory'])
