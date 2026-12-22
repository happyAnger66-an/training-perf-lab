"""Four matched configurations with NVTX ranges around backward and SGD."""
import os
from pathlib import Path
from runpy import run_path
import sys
import torch

HERE = Path(__file__).resolve().parent
OLD = run_path(str(HERE.parents[1]/'02.470-ddp-hook-controls/scripts/bench.py'))
schedule = run_path(str(HERE.parents[1]/'02.528-ddp-single-node/scripts/plan.py'))['schedule']


if __name__ == '__main__':
    if (int(os.environ['WORLD_SIZE']) != 8 or int(os.environ['LOCAL_WORLD_SIZE']) != 8
            or os.environ['RANK'] != os.environ['LOCAL_RANK'] or torch.cuda.device_count()!=8
            or torch.cuda.get_device_capability(int(os.environ['LOCAL_RANK']))!=(9,0)):
        raise RuntimeError('expected 8 local ranks on 8 CC 9.0 GPUs')
    OLD['LIB']['run'](Path(sys.argv[1]),sys.argv[2],number=470,groups={k:OLD['GROUPS'][k] for k in ('b25','v25','b64','v64')},
                      modes=OLD['MODES'],track=True,factory=OLD['factory'],
                      cross=False,schedule_fn=schedule,repeats=3,nvtx=True)
