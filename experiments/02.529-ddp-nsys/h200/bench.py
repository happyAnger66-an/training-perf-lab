"""Single-node matched intervention. Only the lifetime of a Python reference changes."""
import os
from pathlib import Path
import random
from runpy import run_path
import sys
from time import perf_counter_ns as wall, thread_time_ns as cpu


def plan(trial,blocks):
    rng = random.Random(529 if trial=='A' else 1529)
    return [item for _ in range(blocks)
            for item in rng.sample(['normal','detach','hold'],3)]


class Probe:
    def __init__(self,modes,annotate):
        self.modes = modes
        self.annotate = annotate
        self.keep = None

    def begin(self,rep):
        self.mode = self.modes[rep]
        self.rows = []

    def save(self,loss,label):
        self.label = label.replace('lab|','life|')
        if self.mode=='hold':
            self.keep = loss
        elif self.mode=='detach':
            self.keep = loss.detach()

    def leaving(self):
        if self.annotate:
            nvtx.range_push(self.label+'return')
        self.t0 = wall()
        self.c0 = cpu()

    def returned(self):
        self.c1 = cpu()
        self.t1 = wall()
        if self.annotate:
            nvtx.range_pop()

    def release(self):
        if self.annotate:
            nvtx.range_push(self.label+'drop')
        t2 = wall()
        c2 = cpu()
        self.keep = None
        c3 = cpu()
        t3 = wall()
        if self.annotate:
            nvtx.range_pop()
        self.rows.append([self.t1-self.t0,self.c1-self.c0,t2-self.t1,t3-t2,c3-c2])


if __name__=='__main__':
    import torch
    from torch.cuda import nvtx
    here = Path(__file__).resolve().parents[1]
    base = run_path(str(here/'scripts/bench.py'))
    if (int(os.environ['WORLD_SIZE'])!=8 or os.environ['LOCAL_WORLD_SIZE']!='8'
            or os.environ['RANK']!=os.environ['LOCAL_RANK'] or torch.cuda.device_count()!=8
            or torch.cuda.get_device_capability(int(os.environ['LOCAL_RANK']))!=(9,0)):
        raise RuntimeError('requires single-node CC 9.0 x 8')
    trial = sys.argv[2]
    trace = os.environ.get('TRACE_DDP')=='3'
    modes = plan(trial,1 if trace else 5)
    old = base['OLD']
    old['LIB']['run'](Path(sys.argv[1]),trial,number=470,
        groups={k:old['GROUPS'][k] for k in ('b25','v25','b64','v64')},
        modes=old['MODES'],track=True,factory=old['factory'],cross=False,
        schedule_fn=base['schedule'],repeats=len(modes),nvtx=True,probe=Probe(modes,trace))
