"""Bound host staging by joining each slot's final device read before refilling."""
from pathlib import Path
from runpy import run_path
import sys
import torch

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.421-ddp-pin-lifetime/scripts/bench.py'))
clock=LIB['clock']
CASES={f'{pattern}_{mode}':(pattern,'direct') for pattern in ('heavy','mixed')
       for mode in ('loader','pin','keep1','slot1','slot2','slot3','slot4')}


def setup(state,rank,steps):
    capacity=7168 if rank<8 else 4096
    state['arena']=[tuple(torch.empty((capacity,1024),dtype=dt,pin_memory=True)
                          for dt in (torch.bfloat16,torch.float32)) for _ in range(4)]
    state['events']=[torch.cuda.Event() for _ in range(4)]


class Ring(LIB['Source']):
    def __init__(self,shards,mode,state):
        super().__init__(shards,mode,state)
        self.slots=int(mode[-1]) if mode.startswith('slot') else 0
        self.buffers=state['arena'][:self.slots]
        self.done=state['events'][:self.slots]
        self.joins=0
        self.scheduled=0
        self.submitted=0
        self.join_ns=0

    def refill(self,i,shard):
        torch.cuda.set_device(self.device)
        j=i%self.slots
        if i>=self.slots:
            t=clock()
            self.done[j].synchronize()
            self.join_ns+=clock()-t
            self.joins+=1
        t=clock()
        result=tuple(dst[:len(src)].copy_(src) for dst,src in zip(self.buffers[j],shard))
        self.producer_ns+=clock()-t
        self.calls+=1
        return result

    def __next__(self):
        if not self.slots:
            return super().__next__()
        while len(self.pending)<self.slots:
            shard=next(self.loader,None)
            if shard is None:
                break
            if self.scheduled-self.submitted>=self.slots:
                raise ValueError('slot has no completion event')
            self.pending.append(self.pool.submit(self.refill,self.scheduled,shard))
            self.scheduled+=1
        return self.pending.popleft().result()

    def issued(self,i):
        if self.slots:
            assert self.submitted==i
            self.done[i%self.slots].record()
            self.submitted+=1

    def finish(self):
        result=super().finish()
        return dict(result,joins=self.joins,join_ns=self.join_ns,
                    slots=self.slots,submitted=self.submitted,
                    buffer_bytes=sum(t.numel()*t.element_size() for pair in self.buffers for t in pair))


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=422,cases=CASES,source=Ring,setup=setup)
