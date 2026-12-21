"""Cap DMA outstanding lifetimes separately from the futures queue."""
from pathlib import Path
from runpy import run_path
import sys
import torch

SNAP=run_path(str(Path(__file__).resolve().parents[2]/'02.423-ddp-host-memory-peaks/scripts/bench.py'))
LIB=SNAP['LIB']
clock=LIB['clock']
CASES={f'heavy_{mode}':('heavy','direct') for mode in
       ('loader','pin','keep1','keep4','cap1','cap2','cap3','cap4','cap6')}


def setup(state,rank,steps):
    state['arena']=[]
    state['events']=[torch.cuda.Event() for _ in range(6)]


class Credit(SNAP['Snapshot']):
    def __init__(self,shards,mode,state):
        super().__init__(shards,mode,state)
        self.cap=int(mode[-1]) if mode.startswith('cap') else 0
        if self.cap:
            self.events=state['events'][:self.cap]
            self.depth=min(1,self.cap-1)

    def stage(self,pair):
        if self.cap and self.calls>=self.cap:
            t=clock()
            self.events[self.calls%self.cap].synchronize()
            self.join_ns+=clock()-t
            self.joins+=1
        return super().stage(pair)

    def __next__(self):
        if self.cap==1:
            return self.pool.submit(self.stage,next(self.loader)).result()
        return super().__next__()

    def issued(self,i):
        if self.cap:
            self.events[i%self.cap].record()
            self.submitted+=1

    def finish(self):
        return dict(super().finish(),cap=self.cap)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=427,cases=CASES,source=Credit,setup=setup)
