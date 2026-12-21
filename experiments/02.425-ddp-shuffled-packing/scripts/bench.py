"""Compare dense and shuffled row assembly into a two-slot pinned ring."""
from pathlib import Path
from runpy import run_path
import sys
import torch

R=run_path(str(Path(__file__).resolve().parents[2]/'02.422-ddp-pinned-ring/scripts/bench.py'))
LIB=R['LIB']
clock=LIB['clock']
CASES={f'heavy_{mode}':('heavy','direct') for mode in
       ('loader','pin','slot2','identity','random','temporary','blocked')}


def setup(state,rank,steps):
    R['setup'](state,rank,steps)
    rows=7168 if rank<8 else 1024
    gen=torch.Generator().manual_seed(20261222+rank)
    # Each gather reconstitutes exactly the same input tensor.
    state['order']={'identity':torch.arange(rows),
                    'random':torch.randperm(rows,generator=gen),
                    'blocked':(torch.randperm(rows//64,generator=gen)[:,None]*64+
                               torch.arange(64)).flatten()}
    state['order']['temporary']=state['order']['random']


class Pack(R['Ring']):
    def __init__(self,shards,mode,state):
        self.method=mode
        self.idx=state['order'].get(mode)
        if self.idx is not None:
            mode='slot2'
        super().__init__(shards,mode,state)

    def refill(self,i,shard):
        if self.idx is None:
            return super().refill(i,shard)
        torch.cuda.set_device(self.device)
        j=i%self.slots
        if i>=self.slots:
            t=clock()
            self.done[j].synchronize()
            self.join_ns+=clock()-t
            self.joins+=1
        t=clock()
        result=tuple(z[:len(self.idx)] for z in self.buffers[j])
        for src,out in zip(shard,result):
            if self.method=='temporary':
                out.copy_(torch.index_select(src,0,self.idx))
            else:
                torch.index_select(src,0,self.idx,out=out)
        self.producer_ns+=clock()-t
        self.calls+=1
        return result


class Reordered(Pack):
    def __init__(self,shards,mode,state):
        # All preparations below run only in the untimed dry run.
        key='random' if mode=='temporary' else mode
        if key in ('random','blocked'):
            if key not in state:
                idx=state['order'][key].argsort()
                state[key]=[tuple(torch.index_select(x,0,idx) for x in pair) for pair in shards[:4]]
            shards=[state[key][i%4] for i in range(len(shards))]
        super().__init__(shards,mode,state)


if __name__=='__main__':
    LIB['run'](Path(sys.argv[1]),sys.argv[2],number=425,cases=CASES,source=Reordered,setup=setup)
