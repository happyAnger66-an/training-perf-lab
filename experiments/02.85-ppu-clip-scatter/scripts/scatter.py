"""Time one global clip over several independent allocations, including writeback."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.79-ppu-clip-foreach/scripts"))
from shared import Case as Original,init as setup,timing as events

MODES=("native","single","bucket","pack","direct")
CASES=("p4","p16","p64","p256")
T,H,O=512,4096,4096
GUARD=-1234567.


def stages(case):
    return ("post","wall")


def init(out):
    lib=setup(out)
    lib.scatter_op.argtypes=[ct.c_int]+[ct.c_void_p]*5
    lib.scatter_op.restype=None
    return lib


class Case(Original):
    def __init__(self,lib,case,seed):
        super().__init__(lib,"outlier",seed)
        self.p=int(case[1:])
        self.params,self.storage,self.addresses=[],[],[]
        for n in self.sizes():
            buf=self.d.new_full((n+2,H),GUARD)
            view=buf[1:-1]
            param=torch.nn.Parameter(torch.empty_like(view))
            param.grad=view
            self.storage.append(buf)
            self.params.append(param)
            self.addresses.append(view.data_ptr())
        assert sum(self.sizes())==O and len(set(self.addresses))==self.p
        self.rows=torch.tensor([ptr+i*H*4 for ptr,n in zip(self.addresses,self.sizes())
                                for i in range(n)],dtype=torch.int64,device="cuda")
        assert self.rows.numel()==O and all(ptr%16==0 for ptr in self.addresses)
        self.tail=self.post[-3:]
        self.prepare("post")
        assert torch.equal(torch.cat([p.grad for p in self.params]),self.frozen)

    def sizes(self):
        return [O//self.p]*self.p

    def move(self,op,flat):
        self.lib.scatter_op(op,self.rows.data_ptr(),flat.data_ptr(),*self.tail)

    def prepare(self,stage):
        self.move(0,self.frozen)

    def launch(self,mode,stage):
        if mode in ("native","single"):
            self.total=torch.nn.utils.clip_grad_norm_(
                self.params,8192.,norm_type=2.,error_if_nonfinite=False,
                foreach=None if mode=="native" else False)
        elif mode in ("bucket","pack"):
            self.move(1,self.d)
            super().launch("single" if mode=="bucket" else "custom","post")
            self.move(0,self.d)
        else:
            assert mode=="direct"
            self.move(2,self.d)

    def verify(self,mode,stage):
        assert [p.grad.data_ptr() for p in self.params]==self.addresses
        guards=torch.stack([v for b in self.storage for v in (b[0],b[-1])])
        assert (guards==GUARD).all()
        torch.cat([p.grad for p in self.params],out=self.d)
        kind="custom" if mode in ("direct","pack") else "single"
        return dict(parts=self.p,guards=guards.numel(),**super().verify(kind,stage))


def timing(c,mode,stage):
    if stage=="post":
        return events(c,mode,stage)
    values=[]
    for i in range(11):
        c.prepare(stage)
        torch.cuda.synchronize()
        start=perf_counter_ns()
        c.launch(mode,stage)
        torch.cuda.synchronize()
        if i>=4:
            values.append((perf_counter_ns()-start)/1000)
    return values


def bench(out,seed):
    rng=random.Random(seed)
    lib=init(out)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in rng.sample(CASES,len(CASES)):
            c=Case(lib,case,seed)
            items=list(itertools.product(MODES,stages(case)))
            for i in range(1,6):
                rng.shuffle(items)
                for mode,stage in items:
                    row=dict(case=case,mode=mode,stage=stage,seed=seed,round=i,batch=1)
                    if i==1:
                        c.clear(stage)
                        c.launch(mode,stage)
                        row.update(c.verify(mode,stage))
                    row["us"]=timing(c,mode,stage)
                    print(json.dumps(row),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
