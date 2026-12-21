"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.442-ddp-host-ends/scripts/bench.py'))
CYCLES={
    'fixed':(6049,6312,6892,6734,6626,6779,4976,4863,4668,5878,6604,4910),
    'ordered':(4668,4863,4976,4910,6049,5878,6604,6312,6626,6734,6892,6779),
    'plan':(6049,6312,6892,6734,6626,6779,6604,5878,4976,4863,4668,4910),
}

MODES=('loader','pin','keep1','cap2','parity','packed')
CASES={f'{p}_{m}':(p,m) for p in CYCLES for m in MODES}


def layout(scheme,rank,i,cross):
    n=CYCLES[scheme[0]][(rank%8+i)%12]
    side=(rank//8)^((rank+i)%2)
    a=side*4096
    return [a,a+4096,0,n,rank^8,'direct']


class Source(LIB['Pool']):
    def __init__(self,shards,mode,state):
        self.original=LIB['LIB']['counter']()
        z=torch.empty(512,dtype=torch.uint8,pin_memory=True)
        del z
        super().__init__(shards,mode,state)

    def finish(self):
        return dict(super().finish(),original=self.original)


if __name__=='__main__':
    base=LIB['LIB']
    base['run'](Path(sys.argv[1]),sys.argv[2],number=449,cases=CASES,layout=layout,
                source=Source,setup=base['C']['setup'])
