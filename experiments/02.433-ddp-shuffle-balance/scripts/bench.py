"""Evaluate random assembly and direction choices together, holding every row fixed."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.430-ddp-host-policy/scripts/bench.py'))
clock=LIB['clock']
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate')
       for mode in ('loader','pin','slot2','temporary','direct')}


def layout(scheme,rank,i,cross):
    a=4096*((rank//8)^((rank+i)%2 if scheme[0]=='alternate' else 0))
    return [a,a+4096,0,7168,rank^8,'direct']


class Pack(LIB['Combined']):
    def __init__(self,shards,mode,state):
        self.method=mode
        if mode in ('temporary','direct'):
            self.indices=state.setdefault('indices',{})
            cache=state.setdefault('cache',{})
            permutation=[]
            for pair in shards:
                n=len(pair[0])
                if n not in self.indices:
                    gen=torch.Generator().manual_seed(20261222+n)
                    self.indices[n]=torch.randperm(n,generator=gen)
                key=(pair[0].data_ptr(),n)
                if key not in cache:
                    inverse=self.indices[n].argsort()
                    cache[key]=tuple(torch.index_select(t,0,inverse) for t in pair)
                permutation.append(cache[key])
            shards=permutation
            mode='slot2'
        super().__init__(shards,mode,state)

    def refill(self,i,shard):
        if self.method not in ('direct','temporary'):
            return super().refill(i,shard)
        torch.cuda.set_device(self.device)
        j=i%2
        if i>=2:
            t=clock()
            self.done[j].synchronize()
            self.join_ns+=clock()-t
            self.joins+=1
        t=clock()
        idx=self.indices[len(shard[0])]
        result=tuple(buf[:len(idx)] for buf in self.buffers[j])
        for src,out in zip(shard,result):
            if self.method=='direct':
                torch.index_select(src,0,idx,out=out)
            else:
                out.copy_(torch.index_select(src,0,idx))
        self.producer_ns+=clock()-t
        self.calls+=1
        return result


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=433,cases=CASES,layout=layout,source=Pack)
