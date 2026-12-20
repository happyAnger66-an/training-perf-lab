"""Measure the cost of following two alternating sets of parameter gradients."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.85-ppu-clip-scatter/scripts"))
from scatter import Case as Base,init as setup,timing,stages,H,O,GUARD

MODES=("native","cached","checked","select","rebuild")
CASES=("p4","p16","p64","p256")


def init(out):
    lib=setup(out)
    lib.expand_table.argtypes=[ct.c_void_p]*3
    lib.expand_table.restype=None
    return lib


class Case(Base):
    def sizes(self):
        return [w*(1024//self.p) for w in [1,3,4,8]*(self.p//4)]

    def __init__(self,lib,case,seed):
        super().__init__(lib,case,seed)
        other=[torch.full_like(b,GUARD) for b in self.storage]
        pointers=[b[1:-1].data_ptr() for b in other]
        assert len(set(pointers+self.addresses))==2*self.p
        other_rows=torch.tensor([ptr+i*H*4 for ptr,n in zip(pointers,self.sizes())
                                 for i in range(n)],dtype=torch.int64,device="cuda")
        self.pools=[(self.storage,self.addresses,self.rows),(other,pointers,other_rows)]
        self.index=0
        self.host=torch.empty(self.p,dtype=torch.int64,pin_memory=True)
        self.host_array=(ct.c_int64*self.p).from_address(self.host.data_ptr())
        self.ptrs=torch.empty_like(self.host,device="cuda")
        self.mapping=torch.tensor([(j,i) for j,n in enumerate(self.sizes()) for i in range(n)],
                                  dtype=torch.int32,device="cuda")
        self.fresh=torch.empty_like(self.rows)

    def prepare(self,stage):
        if hasattr(self,"pools"):
            old=self.addresses
            self.index^=1
            self.storage,self.addresses,self.rows=self.pools[self.index]
            assert self.addresses!=old
            for p,b in zip(self.params,self.storage):
                p.grad=b[1:-1]
        super().prepare(stage)

    def clear(self,stage):
        for buffers,_,_ in self.pools:
            for b in buffers:
                b.fill_(GUARD)
        self.fresh.zero_()
        super().clear(stage)

    def launch(self,mode,stage):
        if mode=="native":
            return super().launch(mode,stage)
        rows=self.rows
        if mode!="cached":
            ptrs=[p.grad.data_ptr() for p in self.params]
            if mode=="checked":
                if ptrs!=self.addresses:
                    raise ValueError("stale pointers")
            elif mode=="select":
                for _,known,table in self.pools:
                    if known==ptrs:
                        rows=table
                        break
                else:
                    raise ValueError("unknown pool")
            else:
                assert mode=="rebuild"
                self.host_array[:]=ptrs
                self.ptrs.copy_(self.host,non_blocking=False)
                rows=self.fresh
                self.lib.expand_table(self.ptrs.data_ptr(),self.mapping.data_ptr(),rows.data_ptr())
        self.lib.scatter_op(2,rows.data_ptr(),self.d.data_ptr(),*self.tail)

    def verify(self,mode,stage):
        if mode=="rebuild":
            assert torch.equal(self.rows,self.fresh)
        idle=self.pools[self.index^1][0]
        expected=GUARD if not getattr(self,"tracing",False) else None
        if expected is not None:
            assert (torch.cat(idle)==expected).all()
        else:
            assert (torch.stack([v for b in idle for v in (b[0],b[-1])])==GUARD).all()
            assert torch.equal(torch.cat([b[1:-1] for b in idle]),torch.cat([p.grad for p in self.params]))
        return dict(min_rows=min(self.sizes()),max_rows=max(self.sizes()),
                    **super().verify("native" if mode=="native" else "direct",stage))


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
