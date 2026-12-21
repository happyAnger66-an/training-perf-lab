"""Paired host allocator peaks and fixed-buffer copy placement."""
from pathlib import Path
from runpy import run_path
import sys
import torch

R=run_path(str(Path(__file__).resolve().parents[2]/'02.422-ddp-pinned-ring/scripts/bench.py'))
LIB=R['LIB']
CASES={f'{pattern}_{mode}':(pattern,'direct') for pattern in ('heavy','mixed')
       for mode in ('loader','pin','keep1','keep4','main2','slot2','slot4')}


class Snapshot(R['Ring']):
    def __init__(self,shards,mode,state):
        self.sync=mode.startswith('main')
        super().__init__(shards,mode.replace('main','slot'),state)
        self.baseline=LIB['counter']()
        self.reset=False
        reset=getattr(torch.cuda.memory,'reset_peak_host_memory_stats',None)
        if reset and self.baseline:
            try:
                reset()
                self.reset=True
            except (RuntimeError,AttributeError,NotImplementedError):
                pass

    def __next__(self):
        if not self.sync:
            return super().__next__()
        return self.refill(self.submitted,next(self.loader))

    def finish(self):
        return dict(super().finish(),before=self.baseline,reset=self.reset)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=423,cases=CASES,source=Snapshot,setup=R['setup'])
