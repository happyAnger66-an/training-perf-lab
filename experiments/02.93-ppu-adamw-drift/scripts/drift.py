"""Run open-loop AdamW sequences with independent timing and FP64 trajectories."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.91-ppu-adamw-weight-copy/scripts"))
from weights import init as setup

MODES=("native","base","wide","decay","both")
CASES=("cold","warm")
STEPS=(1,2,8,32,128)
T,H,O=128,512,256


def init(out):
    lib=setup(out)
    lib.adjust.argtypes=[ct.c_int]*2+[ct.c_void_p]*11
    lib.adjust.restype=None
    return lib


def relative(x,y):
    return float(torch.linalg.vector_norm(x-y)/torch.linalg.vector_norm(y).clamp_min(1.e-30))


class Sequence:
    def __init__(self,lib,seed,case):
        self.lib=lib
        torch.manual_seed(seed)
        self.offset=0 if case=="cold" else 127
        g=torch.randn(128,T,O)
        g*=torch.tensor([1.,4.,.125,8.]*32).view(128,1,1)
        self.g=g.bfloat16().cuda()
        self.x=torch.randn(128,T,H).bfloat16().cuda()
        self.d=torch.empty(O,H,device="cuda")
        self.param=torch.nn.Parameter(torch.empty_like(self.d))
        self.param.grad=self.d
        self.w=self.param.detach()
        self.m,self.v=torch.empty_like(self.d),torch.empty_like(self.d)
        self.step=self.d.new_empty(())
        self.optim=torch.optim.AdamW([self.param],lr=.001,betas=(.9,.999),
                                     eps=1.e-8,weight_decay=.01,fused=True)
        self.optim.state[self.param].update(step=self.step,exp_avg=self.m,exp_avg_sq=self.v)
        w0=torch.randn(O,H)*.02
        m0=torch.randn(O,H)*.01 if self.offset else torch.zeros(O,H)
        v0=torch.rand(O,H)*.1+.001 if self.offset else torch.zeros(O,H)
        self.initial=[x.cuda() for x in (w0,m0,v0,torch.tensor(float(self.offset)))]
        self.states=self.w,self.m,self.v,self.step
        self.norm,self.scale,self.coeff=(self.d.new_empty(s) for s in ((),(),(2,)))
        self.low=torch.empty_like(self.d,dtype=torch.bfloat16)
        self.tmp=self.d.new_empty(4096,dtype=torch.float64)
        self.scratch=torch.empty_like(self.low)
        self.args=(O*H,*(a.data_ptr() for a in (self.d,self.scratch,self.tmp,self.norm,
                                                 self.scale,*self.states,self.coeff,self.low)))
        self.products=[(T,H,O,g.data_ptr(),x.data_ptr(),self.d.data_ptr())
                       for g,x in zip(self.g,self.x)]
        self.gradients=self.d.new_empty(128,O,H)
        for dest,args in zip(self.gradients,self.products):
            lib.gemm(*args)
            dest.copy_(self.d)
        self.targets={}
        w,m,v=w0.double(),m0.double(),v0.double()
        for i,d in enumerate(self.gradients.cpu(),1):
            t=self.offset+i
            norm=float(torch.linalg.vector_norm(d.double()))
            scale=min(1.,8192./(norm+1.e-6))
            g=d.double()*scale
            m=m*.9+g*.1
            v=v*.999+g.square()*.001
            old=w
            w=old*(1.-.00001)-(.001/(1.-.9**t))*m/(v.sqrt()/(1.-.999**t)**.5+1.e-8)
            if i in STEPS:
                self.targets[i]=(norm,scale,g,w,m,v,w-old)

    def reset(self):
        for dst,src in zip(self.states,self.initial):
            dst.copy_(src)

    def update(self,mode):
        if mode=="native":
            self.total=torch.nn.utils.clip_grad_norm_([self.param],8192.,foreach=None)
            self.optim.step()
            self.low.copy_(self.w)
        else:
            self.lib.adjust(MODES.index(mode)-1,*self.args)

    def run(self,mode):
        for args in self.products:
            self.lib.gemm(*args)
            self.update(mode)

    def verify(self,mode):
        self.reset()
        checks=[]
        for i,d in enumerate(self.gradients,1):
            if i in STEPS:
                prev=self.w.cpu().double()
                self.lib.gemm(*self.products[i-1])
                assert torch.equal(self.d,d)
                self.low.fill_(float("nan"))
            self.d.copy_(d)
            self.update(mode)
            if i not in STEPS:
                continue
            n,s,g,w,m,v,delta=self.targets[i]
            total=self.total if mode=="native" else self.norm
            scale=torch.clamp(8192./(total+1.e-6),max=1.) if mode=="native" else self.scale
            out=self.w.cpu()
            low=self.low.cpu().view(torch.int16)
            assert torch.equal(low,out.bfloat16().view(torch.int16))
            assert self.step.item()==i+self.offset
            assert self.param.grad.data_ptr()==self.d.data_ptr()
            checks.append(dict(i=i,step=i+self.offset,checked=self.d.numel(),ref=n,norm=total.item(),
                               ideal=s,scale=scale.item(),low_self=0,
                               low_diff=int((low!=w.float().bfloat16().view(torch.int16)).sum()),
                               g_rel=relative(self.d.cpu().double(),g),w_rel=relative(out.double(),w),
                               m_rel=relative(self.m.cpu().double(),m),v_rel=relative(self.v.cpu().double(),v),
                               delta_rel=relative(out.double()-prev,delta),
                               w_max=float((out.double()-w).abs().max())))
        return checks


def bench(out,seed):
    torch.set_num_threads(2)
    lib=init(out)
    rng=random.Random(seed)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in rng.sample(CASES,len(CASES)):
            c=Sequence(lib,seed,case)
            for i in range(1,6):
                for mode in rng.sample(MODES,len(MODES)):
                    row=dict(seed=seed,case=case,mode=mode,round=i,batch=128,us=[])
                    if i==1:
                        row["checks"]=c.verify(mode)
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    c.reset()
                    c.run(mode)
                    torch.cuda.synchronize()
                    for _ in range(3):
                        c.reset()
                        a.record()
                        c.run(mode)
                        b.record()
                        b.synchronize()
                        assert c.step.item()==128+c.offset
                        row["us"].append(a.elapsed_time(b)*1000/128)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
