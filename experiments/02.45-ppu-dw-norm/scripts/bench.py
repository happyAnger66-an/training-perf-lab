"""Measure a linear-layer gradient, L2 statistic and fixed-scale BF16 copy."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys

import torch

MODES=("torch","split","fused")
DISTS=("standard","tiny","wide")
SIZES=(1024,4096,8192)


def init(out):
    torch.cuda.init()
    assert torch.cuda.current_stream().cuda_stream==0
    assert torch.cuda.get_device_properties(0).warp_size==32
    lib=ct.CDLL(str((out/"trace.so").resolve()))
    lib.init_handle.restype=ct.c_int
    for name,ints,ptrs in (("reference",3,4),("gemm",3,3),("post",2,4),("close_handle",0,0)):
        f=getattr(lib,name)
        f.argtypes=[ct.c_int]*ints+[ct.c_void_p]*ptrs
        f.restype=None
    assert lib.init_handle()==130000
    return lib


class Case:
    def __init__(self,lib,o,dist,rng):
        t,h=256,4096
        def sample(cols):
            return torch.randint(-8,9,(t,cols),dtype=torch.int32).float()/8
        g,x=sample(o),sample(h)
        if dist=="wide":
            g*=2.**(torch.arange(o)%25-12).float()
        elif dist=="tiny":
            g*=2.**-40
        self.g,self.x=g.bfloat16().cuda(),x.bfloat16().cuda()
        self.d=torch.empty((o,h),device="cuda",dtype=torch.float32)
        self.lo=torch.empty_like(self.d,dtype=torch.bfloat16)
        self.scratch=self.d.new_empty(4096)
        self.norm=self.d.new_empty(())
        self.lib=lib
        self.gemm_args=(t,h,o,self.g.data_ptr(),self.x.data_ptr(),self.d.data_ptr())
        self.post_args=(o*h,self.d.data_ptr(),self.lo.data_ptr(),self.scratch.data_ptr(),self.norm.data_ptr())
        gt=torch.empty((o,t),device="cuda",dtype=torch.bfloat16)
        self.d.fill_(float("nan"))
        lib.reference(*self.gemm_args[:-1],gt.data_ptr(),self.d.data_ptr())
        self.ref=self.d.cpu()
        assert torch.isfinite(self.ref).all()
        ids=rng.sample(range(h*o),257)
        rows=[i//h for i in ids]
        cols=[i%h for i in ids]
        assert torch.equal(self.ref[rows,cols].double(),(g[:,rows].double()*x[:,cols].double()).sum(0))
        self.ref_norm=torch.linalg.vector_norm(self.ref.double()).item()
        self.ref_lo=(self.ref/128).bfloat16().view(torch.int16)
        self.d.fill_(float("nan"))
        lib.gemm(*self.gemm_args)
        assert torch.equal(self.d.cpu().view(torch.int32),self.ref.view(torch.int32))

    def launch(self,mode,full):
        if full:
            self.lib.gemm(*self.gemm_args)
        if mode=="torch":
            torch.linalg.vector_norm(self.d,out=self.norm)
            torch.mul(self.d,1/128,out=self.lo)
        else:
            self.lib.post(int(mode=="fused"),*self.post_args)

    def poison(self,full):
        if full:
            self.d.fill_(float("nan"))
        for a in (self.lo,self.scratch,self.norm):
            a.fill_(float("nan"))
        torch.cuda.synchronize()

    def check(self):
        assert torch.equal(self.ref.view(torch.int32),self.d.cpu().view(torch.int32))
        assert torch.equal(self.ref_lo,self.lo.cpu().view(torch.int16))
        value=self.norm.item()
        assert self.ref_norm>0 and abs(value/self.ref_norm-1)<=1e-5,(value,self.ref_norm)
        return dict(checked=self.d.numel(),ref=self.ref_norm,norm=value,cpu=257)


def timing(fn,batch=4):
    start,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    start.record()
    end.record()
    for _ in range(4):
        fn()
    end.synchronize()
    samples=[]
    for _ in range(7):
        start.record()
        for _ in range(batch):
            fn()
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end)*1000/batch)
    return samples


def bench(out,seed):
    rng=random.Random(seed)
    torch.manual_seed(seed)
    lib=init(out)
    cases=list(itertools.product(SIZES,DISTS))
    rng.shuffle(cases)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for o,dist in cases:
            c=Case(lib,o,dist,rng)
            modes=list(itertools.product(MODES,(True,False)))
            for i in range(1,6):
                rng.shuffle(modes)
                for mode,full in modes:
                    row=dict(t=256,h=4096,o=o,seed=seed,version=130000,dist=dist,
                             mode=mode,full=full,batch=4,round=i)
                    if i==1:
                        c.poison(full)
                        c.launch(mode,full)
                        row.update(c.check())
                    row["us"]=timing(lambda:c.launch(mode,full))
                    print(json.dumps(row),file=f,flush=True)
            print(o,dist,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
