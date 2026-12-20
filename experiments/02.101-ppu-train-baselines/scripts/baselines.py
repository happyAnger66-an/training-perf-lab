"""Challenge the default PyTorch clip and optimizer on identical feedback data."""
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.99-ppu-adamw-train/scripts"))
from train import Sequence as Original,init

MODES=("native","single","manual","scalar","tensor","clip","split","base","combo")
CASES=("linear",)
STEPS=(1,8,32,128,255,256)
T,H,O=128,512,256


class Sequence(Original):
    def __init__(self,lib,seed,case):
        super().__init__(lib,seed,case)
        self.scalar=torch.optim.AdamW([self.param],lr=.001,betas=(.9,.999),
                                      eps=1.e-8,weight_decay=.01,foreach=False,
                                      capturable=True,fused=False)
        self.scalar.state[self.param].update(step=self.step,exp_avg=self.m,exp_avg_sq=self.v)
        self.clip_args=self.args[:6]
        self.adam_args=self.args[:-1]
        self.ptrs=[x.data_ptr() for x in (*self.states,self.d)]

    def update(self,mode):
        if mode in ("native","base","both","combo"):
            return super().update(mode)
        if mode=="split":
            self.lib.adam(0,*self.adam_args)
        else:
            if mode=="clip":
                self.lib.inplace(0,0,*self.clip_args)
            elif mode=="single":
                self.total=torch.nn.utils.clip_grad_norm_([self.param],8192.,foreach=False)
            else:
                assert mode in ("manual","scalar","tensor")
                self.total=torch.linalg.vector_norm(self.d)
                self.d.mul_(torch.clamp(8192./(self.total+1.e-6),max=1.))
            if mode=="scalar":
                self.scalar.step()
            elif mode=="tensor":
                self.step.add_(1.)
                self.m.lerp_(self.d,.1)
                self.v.mul_(.999).addcmul_(self.d,self.d,value=.001)
                lr=.001/(1.-torch.pow(.9,self.step))
                denom=self.v.sqrt().div_((1.-torch.pow(.999,self.step)).sqrt()).add_(1.e-8)
                self.w.mul_(1.-.001*.01).sub_(self.m*lr/denom)
            else:
                self.optim.step()
        self.low.copy_(self.w)

    def addresses(self):
        for opt in (self.optim,self.scalar):
            state=opt.state[self.param]
            actual=(self.param,state["exp_avg"],state["exp_avg_sq"],state["step"],self.param.grad)
            assert [t.data_ptr() for t in actual]==self.ptrs

    def verify(self,mode):
        self.reset()
        checks=[]
        for i,batch in enumerate(self.batches,1):
            self.forward_backward(batch)
            if i in STEPS:
                norm=float(torch.linalg.vector_norm(self.d.cpu().double()))
                self.low.fill_(float("nan"))
            self.update(mode)
            if i in STEPS:
                self.addresses()
                assert self.step.item()==i
                assert torch.equal(self.low.view(torch.int16),self.w.bfloat16().view(torch.int16))
                assert all(torch.isfinite(t).all() for t in (*self.states,self.d))
                assert self.v.min()>=0
                train,test=self.losses()
                checks.append(dict(i=i,step=int(self.step.item()),checked=self.d.numel(),
                                   start=self.start,train=train,test=test,low_self=0,
                                   ref=norm,norm=float(self.total if mode in MODES[:5] else self.norm),
                                   clipped=float(torch.linalg.vector_norm(self.d.cpu().double()))))
        if mode=="combo":
            saved=[x.clone() for x in (*self.states,self.d,self.low)]
            self.reset()
            self.run("both")
            for x,y in zip((*self.states,self.d,self.low),saved):
                assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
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
                    row=dict(seed=seed,case=case,mode=mode,round=i,batch=256,us=[],wall=[])
                    if i==1:
                        row["checks"]=c.verify(mode)
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    c.reset()
                    c.run(mode)
                    torch.cuda.synchronize()
                    for _ in range(3):
                        c.reset()
                        torch.cuda.synchronize()
                        start=perf_counter_ns()
                        a.record()
                        c.run(mode)
                        b.record()
                        b.synchronize()
                        row["wall"].append((perf_counter_ns()-start)/256000)
                        c.addresses()
                        assert c.step.item()==256+c.offset
                        row["us"].append(a.elapsed_time(b)*1000/256)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
