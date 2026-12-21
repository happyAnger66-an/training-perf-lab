"""Compare one host pool across windows with equivalent fresh allocations."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.442-ddp-host-ends/scripts/bench.py'))
BASE=LIB['LIB']
MODES=('loader','pin','keep1','cap2','ends','persist')
CASES={f'{d}_{m}':(d,m) for d in ('fixed','rotate') for m in MODES}


def layout(scheme,rank,i,cross):
    side=(rank//8)^((rank+i)%2)
    if scheme[0]=='rotate':
        side^=rank%2
    a=4096*side
    return [a,a+4096,0,7168,rank^8,'direct']


def setup(state,rank,steps):
    BASE['C']['setup'](state,rank,steps)
    state['poolxy']=[tuple(torch.empty((8192,1024),dtype=dt,pin_memory=True)
                           for dt in (torch.bfloat16,torch.float32))]


class Source(LIB['Pool']):
    def __init__(self,shards,mode,state):
        torch.empty(512,dtype=torch.uint8,pin_memory=True)
        self.resident=mode=='persist'
        if self.resident:
            BASE['Combined'].__init__(self,shards,'slot2',state)
            self.buffers=state['poolxy']
            self.kind='ends'
            self.capacity=[8192]
        else:
            super().__init__(shards,mode,state)

    def finish(self):
        return dict(super().finish(),resident=self.resident)


if __name__=='__main__':
    BASE['run'](Path(sys.argv[1]),sys.argv[2],number=451,cases=CASES,layout=layout,source=Source,setup=setup)
