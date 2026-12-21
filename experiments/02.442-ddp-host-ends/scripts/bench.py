"""Two reusable ends with event-guarded writes and per-window pinned allocation."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.430-ddp-host-policy/scripts/bench.py'))
clock=LIB['clock']
CUSTOM=('plain','parity','ends','packed')
CASES={f'{policy}_{mode}':(policy,mode) for policy in ('fixed','alternate')
       for mode in ('loader','pin','keep1','cap2',*CUSTOM)}


class Pool(LIB['Combined']):
    def __init__(self,shards,mode,state):
        super().__init__(shards,'slot2' if mode in CUSTOM else mode,state)
        self.kind=mode
        self.capacity=[]
        if not self.slots:
            return
        sizes=[len(x) for x,y in shards]
        if mode=='plain':
            self.capacity=[max(sizes)]*2
        elif mode=='parity':
            self.capacity=[max(sizes[j::2]) for j in (0,1)]
        else:
            self.capacity=[max(a+b for a,b in zip(sizes,sizes[1:]))]
        if mode=='packed':
            self.raw=torch.empty(self.capacity[0]*6144,dtype=torch.uint8,pin_memory=True)
        else:
            self.buffers=[tuple(torch.empty((n,1024),dtype=dt,pin_memory=True)
                                for dt in (torch.bfloat16,torch.float32)) for n in self.capacity]

    def refill(self,i,shard):
        torch.cuda.set_device(self.device)
        j=i%2
        if i>=2:
            t=clock()
            self.done[j].synchronize()
            self.join_ns+=clock()-t
            self.joins+=1
        t=clock()
        n=len(shard[0])
        if self.kind=='packed':
            raw=self.raw[-6144*n:] if j else self.raw[:6144*n]
            target=(raw[:2048*n].view(torch.bfloat16).view(n,1024),
                    raw[2048*n:].view(torch.float32).view(n,1024))
        elif self.kind=='ends':
            target=tuple(x[-n:] if j else x[:n] for x in self.buffers[0])
        else:
            target=tuple(x[:n] for x in self.buffers[j])
        out=tuple(dst.copy_(src) for dst,src in zip(target,shard))
        self.producer_ns+=clock()-t
        self.calls+=1
        return out

    def finish(self):
        trace=super().finish()
        trace.update(capacity=self.capacity,buffer_bytes=sum(self.capacity)*6144)
        return trace


def run(number,layout,cases=CASES):
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=number,source=Pool,cases=cases,
               layout=layout,setup=LIB['C']['setup'])


if __name__=='__main__':
    run(442,LIB['layout'])
