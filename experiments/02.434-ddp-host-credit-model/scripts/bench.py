"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.430-ddp-host-policy/scripts/bench.py'))
SIZES=(4480,7168,5120,5632,4224,6144,6400,6912,4352,6656,4608,4096)
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate','greedy')
       for mode in ('loader','pin','cap2','slot2')}


def direction(policy,pair,i):
    if policy=='fixed':
        return 0
    if policy=='alternate':
        return (pair+i)%2
    if policy!='greedy':
        raise ValueError(policy)
    gap=0
    for j in range(i+1):
        reverse=int(gap>0) if gap else pair%2
        excess=SIZES[(j+pair)%12]-4096
        gap+=(-1 if reverse else 1)*excess
    return reverse


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    pair=rank%8
    n=SIZES[(i+pair)%12]
    a=4096*((rank//8)^direction(policy,pair,i))
    return [a,a+4096,0,n,rank^8,'direct']


def setup(state,rank,steps):
    LIB['setup'](state,rank,steps)
    state['alloc']={}
    for n in sorted(set(SIZES)|{8192-v for v in SIZES}):
        before=LIB['counter']()['active_bytes.current']
        pair=[torch.empty((n,1024),pin_memory=True,dtype=t) for t in (torch.bfloat16,torch.float32)]
        added=LIB['counter']()['active_bytes.current']-before
        if added<6144*n or not all(t.is_pinned() for t in pair):
            raise ValueError('invalid host allocation')
        state['alloc'][n]=added
        del pair


class Probe(LIB['Combined']):
    def __init__(self,shards,mode,state):
        super().__init__(shards,mode,state)
        self.allocated=[state['alloc'][len(pair[0])] for pair in shards]

    def finish(self):
        return dict(super().finish(),allocated=self.allocated)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=434,cases=CASES,layout=layout,source=Probe,setup=setup)
