"""Discontiguous branch inputs with fixed or refreshed device pointer tables."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.63-ppu-dw-batched-g/scripts"))
import shared
from shared import TS,LS,PARTS,clip

MODES=("direct","stack","refresh","pointer")


def init(out):
    lib=shared.init(out)
    lib.pointer_batch.argtypes=[ct.c_int]*4+[ct.c_void_p]
    lib.pointer_batch.restype=None
    return lib


class Case(shared.Case):
    def __init__(self,lib,t,l,p,seed):
        super().__init__(lib,t,l,p,seed)
        # Shuffle the backing allocations and preserve the original logical order.
        rng=random.Random(seed)
        def scatter(src):
            items=[torch.empty_like(a) for a in src]
            rng.shuffle(items)
            for dst,v in zip(items,src):
                dst.copy_(v)
            ptr=[a.data_ptr() for a in items]
            assert len(set(ptr))==p and len(set(b-a for a,b in zip(ptr,ptr[1:])))>1
            return items
        self.us,self.qs=scatter(self.u),scatter(self.q)
        views=self.packed.chunk(p,dim=1)
        self.direct=[(t,l,self.w,8192,a.data_ptr(),b.data_ptr(),c.data_ptr())
                     for a,b,c in zip(self.us,self.qs,views)]
        ptrs=[[v.data_ptr() for v in group] for group in (self.qs,self.us,views)]
        self.host=torch.tensor(ptrs,dtype=torch.int64,pin_memory=True)
        self.table=self.host.cuda()
        self.pointer_args=(t,l,p,self.w,self.table.data_ptr())
        self.bytes=(self.u.numel()+self.q.numel())*2

    def clear(self,mode,full):
        super().clear(mode,full)
        if mode=="stack":
            self.u.fill_(float("nan"))
            self.q.fill_(float("nan"))
        if mode=="refresh":
            self.table.zero_()

    def launch(self,mode,full):
        if mode=="direct":
            return super().launch(mode,full)
        if mode=="stack":
            torch.stack(self.us,out=self.u)
            torch.stack(self.qs,out=self.q)
            self.lib.batched(*self.args["interleave"])
        else:
            if mode=="refresh":
                self.table.copy_(self.host,non_blocking=True)
            self.lib.pointer_batch(*self.pointer_args)
        if full:
            self.consume(mode)

    def verify(self,mode):
        if mode=="stack":
            assert torch.equal(self.u,torch.stack(self.us)) and torch.equal(self.q,torch.stack(self.qs))
        assert torch.equal(self.table.cpu(),self.host)
        return dict(stack_bytes=self.bytes if mode=="stack" else 0,
                    h2d=24*self.p if mode=="refresh" else 0,**super().verify(mode))


def bench(out,seed):
    rng=random.Random(seed)
    lib=init(out)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for t,l,p in rng.sample(list(itertools.product(TS,LS,PARTS)),len(TS)*len(LS)*len(PARTS)):
            c=Case(lib,t,l,p,seed)
            modes=list(itertools.product(MODES,(True,False)))
            for i in range(1,6):
                rng.shuffle(modes)
                for mode,full in modes:
                    row=dict(t=t,l=l,h=4096,o=8192,p=p,seed=seed,version=130000,dist="independent",
                             mode=mode,full=full,batch=2,round=i)
                    if i==1:
                        c.clear(mode,full)
                        c.launch(mode,full)
                        if not full:
                            c.consume(mode)
                        row.update(c.verify(mode))
                    row["us"]=clip.timing(lambda:c.launch(mode,full),batch=2)
                    print(json.dumps(row),file=f,flush=True)
            print(t,l,p,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
