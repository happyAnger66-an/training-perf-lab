"""Test schedule sensitivity at fixed input volume and fixed training rows."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.430-ddp-host-policy/scripts/bench.py'))
from functools import lru_cache
from itertools import product

SIZES=(7168,4352,6656,4608,6912,4096,6144,4352,7168,4480,6400,4224)
POLICIES=('fixed','alternate','mean','burst')
CASES={f'{policy}_{mode}':(policy,mode) for policy in POLICIES
       for mode in ('loader','pin','cap2','slot2')}


def score(load):
    # Worst endpoint, both for a 12-step window and two consecutive batches.
    total=abs(sum(load))
    pair=max(abs(a+b) for a,b in zip(load,load[1:]))
    return total,pair


@lru_cache(None)
def choose(policy,pair):
    if policy=='fixed':
        return (0,)*12
    if policy=='alternate':
        return tuple((pair+i)%2 for i in range(12))
    deltas=[SIZES[(i+pair)%12]-4096 for i in range(12)]
    options=[]
    for tail in product((0,1),repeat=11):
        bits=(pair%2,)+tail
        total,burst=score([(-d if b else d) for b,d in zip(bits,deltas)])
        if policy=='mean':
            options.append((total,burst,bits))
        elif policy=='burst' and total<=12*512:
            options.append((burst,total,bits))
    return min(options)[2]


def layout(scheme,rank,i,cross):
    policy,mode=scheme
    pair=rank%8
    a=4096*((rank//8)^choose(policy,pair)[i])
    return [a,a+4096,0,SIZES[(i+pair)%12],rank^8,'direct']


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
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=435,cases=CASES,layout=layout,source=Probe,setup=setup)
