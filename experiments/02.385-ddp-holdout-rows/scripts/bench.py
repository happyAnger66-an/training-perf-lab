"""Validate a pre-registered activation-memory prediction."""
from pathlib import Path
from runpy import run_path
import sys
from torch import nn

PROBE=run_path(str(Path(__file__).resolve().parents[2]/'02.382-ddp-loss-lifetime/scripts/bench.py'))
CASES={f'{place}_{path}':(place,path) for place in ['plain','head','tail','all']
       for path in ['square','manual','mse']}
WIDTH=1024


class Model(PROBE['LIB']['Network']):
    def __init__(self):
        nn.Module.__init__(self)
        self.layers=nn.ModuleList(nn.Linear(WIDTH,WIDTH,bias=False,device="cuda") for _ in range(16))


if __name__=='__main__':
    PROBE['LIB']['run'](Path(sys.argv[1]),sys.argv[2],number=385,cases=CASES,
                        loss_fn=PROBE['objective'],heavy=5120,width=WIDTH,model=Model)
