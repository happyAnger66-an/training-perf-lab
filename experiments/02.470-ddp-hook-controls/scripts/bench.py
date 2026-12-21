"""Paired overhead of native, Python all-reduce and event-marked Python all-reduce."""
from pathlib import Path
from runpy import run_path
import sys
import torch
import torch.distributed as dist

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.468-ddp-bucket-pipeline/scripts/bench.py'))
CAPS=(25,4,16,64)
GROUPS={prefix+str(cap):cap for cap in CAPS for prefix in 'bhv'}
MODES=('e001',)


class Journal:
    def __init__(self,steps,events):
        self.active=False
        self.events=events
        self.steps=steps
        self.index=0
        if events:
            def event():
                e=torch.cuda.Event(enable_timing=True)
                e.record()
                return e
            self.grid=[[(event(),event()) for _ in range(16)] for _ in range(steps)]

    def begin(self,zero):
        self.active=self.events
        self.zero=zero
        self.seen=[[] for _ in range(self.steps)]

    def end(self):
        self.active=False
        if not self.events:
            return []
        def value(e):
            return round(self.zero.elapsed_time(e)*1000,3)
        return [[[j,n,value(self.grid[i][j][0]),value(self.grid[i][j][1])]
                 for j,n in row] for i,row in enumerate(self.seen)]


def average(state,bucket):
    dest=bucket.buffer()
    pair=None
    if state.active:
        i,j=state.index,bucket.index()
        pair=state.grid[i][j]
        state.seen[i].append((j,dest.numel()*dest.element_size()))
        pair[0].record()
    dest.div_(dist.get_world_size())
    pending=dist.all_reduce(dest,async_op=True).get_future()

    def finish(future):
        result=future.value()[0]
        if pair is not None:
            pair[1].record()
        return result

    return pending.then(finish)


def factory(net,group,steps):
    if group.startswith('b'):
        return None
    state=Journal(steps,group.startswith('v'))
    net.register_comm_hook(state,average)
    return state


def run(number,groups=GROUPS,modes=MODES,steps=12,repeats=7):
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=number,groups=groups,modes=modes,
               steps=steps,repeats=repeats,track=True,factory=factory)


if __name__=='__main__':
    run(470)
