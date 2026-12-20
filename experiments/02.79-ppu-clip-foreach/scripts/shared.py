"""Measure in-place clipping without a copy, with a new gradient for every call."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.47-ppu-dw-clip/scripts"))
import clip

MODES=("native","foreach","single","manual","custom")
CASES=("gauss","outlier","small","zero")
T,H,O=512,4096,4096


def stages(case):
    return ("post","chain")


def init(out):
    lib=clip.init(out)
    lib.inplace.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    lib.inplace.restype=None
    return lib


class Case:
    def __init__(self,lib,case,seed):
        self.lib,self.case=lib,case
        torch.manual_seed(seed)
        g=torch.randn(T,O)
        x=torch.randn(T,H)
        if case=="outlier":
            g[:,::257]*=128.
        if case=="small":
            g*=1./128
        if case=="zero":
            g.zero_()
        g,x=g.bfloat16(),x.bfloat16()
        self.g,self.x=g.cuda(),x.cuda()
        self.d=torch.empty((O,H),dtype=torch.float32,device="cuda")
        self.param=torch.nn.Parameter(torch.empty_like(self.d))
        self.param.grad=self.d
        self.args=(T,H,O,self.g.data_ptr(),self.x.data_ptr(),self.d.data_ptr())
        self.d.fill_(float("nan"))
        lib.gemm(*self.args)
        self.frozen=self.d.clone()
        self.ref=self.frozen.cpu()
        assert torch.isfinite(self.ref).all()
        idx=random.Random(seed).sample(range(O*H),257)
        rows,cols=[i//H for i in idx],[i%H for i in idx]
        products=g[:,rows].double()*x[:,cols].double()
        self.dot_error=((self.ref[rows,cols].double()-products.sum(0)).abs()/
                        products.abs().sum(0).clamp_min(1.)).max().item()
        assert self.dot_error<1e-5
        self.r=torch.linalg.vector_norm(self.ref.double()).item()
        self.ideal=min(1.,8192./(self.r+1e-6))
        self.target=(self.ref.double()*self.ideal).float()
        self.target_norm=torch.linalg.vector_norm(self.target.double()).item()
        self.lo=torch.empty_like(self.d,dtype=torch.bfloat16)
        self.work=self.d.new_empty(4096,dtype=torch.float64)
        self.norm,self.scale=self.d.new_empty(()),self.d.new_empty(())
        self.post=(O*H,self.d.data_ptr(),self.lo.data_ptr(),self.work.data_ptr(),
                   self.norm.data_ptr(),self.scale.data_ptr())

    def clear(self,stage):
        self.norm.fill_(float("nan"))
        self.scale.fill_(float("nan"))
        self.lo.fill_(float("nan"))
        self.d.fill_(float("nan"))
        self.prepare(stage)

    def prepare(self,stage):
        if stage=="post":
            self.d.copy_(self.frozen)

    def launch(self,mode,stage):
        if stage=="chain":
            self.lib.gemm(*self.args)
        if mode=="custom":
            self.lib.inplace(0,0,*self.post)
        elif mode=="manual":
            self.total=torch.linalg.vector_norm(self.d,ord=2)
            self.d.mul_(torch.clamp(8192./(self.total+1e-6),max=1.))
        else:
            how={"native":None,"foreach":True,"single":False}[mode]
            self.total=torch.nn.utils.clip_grad_norm_([self.param],8192.,norm_type=2.,
                                                      error_if_nonfinite=False,foreach=how)

    def verify(self,mode,stage):
        got=self.d.cpu()
        assert torch.isnan(self.lo).all()
        assert self.param.grad.data_ptr()==self.d.data_ptr() and torch.isfinite(got).all()
        if mode!="custom":
            n=self.total.item()
            s=torch.clamp(8192./(self.total+1e-6),max=1.).item()
        else:
            n,s=self.norm.item(),self.scale.item()
        assert 0<s<=1 and n>=0
        diff=(got-self.target).double()
        rel=torch.linalg.vector_norm(diff).item()/max(1.,self.target_norm)
        expected=self.ref*s
        actual_max=(got-expected).abs().max().item()
        assert actual_max<=2.e-6*max(1.,expected.abs().max().item())
        return dict(checked=O*H,dot_error=self.dot_error,ref=self.r,norm=n,scale=s,
                    ideal=self.ideal,actual_max=actual_max,rel_l2=rel,max_abs=diff.abs().max().item(),
                    fp32_diff=(got!=self.target).sum().item(),unused_copy=1)


def timing(c,mode,stage):
    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
    a.record()
    b.record()
    for _ in range(4):
        c.prepare(stage)
        c.launch(mode,stage)
    torch.cuda.synchronize()
    values=[]
    for _ in range(7):
        c.prepare(stage)
        a.record()
        c.launch(mode,stage)
        b.record()
        b.synchronize()
        values.append(a.elapsed_time(b)*1000)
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
