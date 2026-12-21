"""Transfer the host-placement factorial to overlapping DDP windows."""
from pathlib import Path
from runpy import run_path
import os
import sys
import torch

EXP=Path(__file__).resolve().parents[2]
LIB=run_path(str(EXP/'02.451-ddp-persistent-pool/scripts/bench.py'))
AFF=run_path(str(EXP/'02.452-host-affinity/scripts/bench.py'))
BASE=LIB['BASE']
MODES=('loader','pin','keep1','cap2','p00','p01','p10','p11','auto')
CASES={f'{d}_{m}':(d,m) for d in ('fixed','rotate') for m in MODES}


def setup(state,rank,steps):
    BASE['C']['setup'](state,rank,steps)
    allowed,cpus,nodes=AFF['topology'](rank%8)
    state.update(cpus=cpus,nodes=nodes,pairs={})
    try:
        for side in ([0,1] if sys.argv[2]=='A' else [1,0]):
            AFF['bind'](cpus[side])
            state['pairs'][side]=[tuple(torch.empty((8192,1024),dtype=dt,pin_memory=True).zero_()
                                        for dt in (torch.bfloat16,torch.float32))]
    finally:
        os.sched_setaffinity(0,allowed)


class Source(LIB['Source']):
    def __init__(self,shards,mode,state):
        self.placement=mode
        self.nodes=state['nodes']
        self.cpus=state['cpus']
        self.chosen=None
        if mode in ('p00','p01','p10','p11','auto'):
            side=0 if mode=='auto' else int(mode[1])
            state['poolxy']=state['pairs'][side]
            if mode!='auto':
                self.chosen=self.cpus[int(mode[2])]
            mode='persist'
        super().__init__(shards,mode,state)

    def refill(self,i,shard):
        if self.chosen is not None and i==0:
            self.previous=os.sched_getaffinity(0)
            assert self.chosen in self.previous
            AFF['bind'](self.chosen)
        result=super().refill(i,shard)
        if self.chosen is not None and i==11:
            os.sched_setaffinity(0,self.previous)
            assert os.sched_getaffinity(0)==self.previous
        return result

    def finish(self):
        return dict(super().finish(),placement=self.placement,nodes=self.nodes,
                    cpus=self.cpus,chosen=self.chosen)


if __name__=='__main__':
    BASE['run'](Path(sys.argv[1]),sys.argv[2],number=454,cases=CASES,layout=LIB['layout'],
                source=Source,setup=setup)
