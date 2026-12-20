"""Compare a fused clip-and-update to PyTorch and a matched split kernel."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.79-ppu-clip-foreach/scripts"))
from shared import Case as Base,init as setup,timing,stages

MODES=("native","clip","split","fused")
CASES=("gauss","outlier","small")


def init(out):
    lib=setup(out)
    lib.adam.argtypes=[ct.c_int]*2+[ct.c_void_p]*10
    lib.adam.restype=None
    return lib


class Case(Base):
    def __init__(self,lib,case,seed):
        super().__init__(lib,case,seed)
        shape=self.d.shape
        w0=torch.randn(shape)*.02
        m0=torch.randn(shape)*.01
        v0=torch.rand(shape)*.1+.001
        self.initial=[x.cuda() for x in (w0,m0,v0,torch.tensor(127.))]
        self.step=self.initial[-1].clone()
        self.m,self.v=self.initial[1].clone(),self.initial[2].clone()
        self.w=self.param.detach()
        self.coeff=self.d.new_empty(2)
        self.optim=torch.optim.AdamW([self.param],lr=.001,betas=(.9,.999),
                                     eps=1.e-8,weight_decay=.01,fused=True)
        self.optim.state[self.param].update(step=self.step,exp_avg=self.m,exp_avg_sq=self.v)
        self.tensors=(self.w,self.m,self.v,self.step)
        self.pointers=tuple(t.data_ptr() for t in self.tensors)
        self.adam_args=(*self.post,*self.pointers,self.coeff.data_ptr())
        g=self.ref.double()*self.ideal
        m=m0.double()*.9+.1*g
        v=v0.double()*.999+.001*g.square()
        w=w0.double()*(1.-.001*.01)-(.001/(1.-.9**128))*m/(v.sqrt()/(1.-.999**128)**.5+1.e-8)
        self.targets=(w,m,v,w-w0.double())
        self.w0=w0

    def prepare(self,stage):
        super().prepare(stage)
        for dst,src in zip(self.tensors,self.initial):
            dst.copy_(src)

    def launch(self,mode,stage):
        if mode in ("native","clip"):
            super().launch("native" if mode=="native" else "custom",stage)
            self.optim.step()
        else:
            if stage=="chain":
                self.lib.gemm(*self.args)
            self.lib.adam(int(mode=="fused"),*self.adam_args)

    def verify(self,mode,stage):
        assert self.step.item()==128 and self.param.data_ptr()==self.w.data_ptr()
        state=self.optim.state[self.param]
        assert tuple(t.data_ptr() for t in (self.param,state["exp_avg"],state["exp_avg_sq"],
                                            state["step"]))==self.pointers
        values=super().verify("native" if mode=="native" else "custom",stage)
        values["step"]=128
        for j,name in enumerate(("w","m","v","delta")):
            target=self.targets[j]
            value=self.tensors[j%3].cpu().double()
            if j==3:
                value-=self.w0.double()
            diff=value-target
            assert torch.isfinite(diff).all()
            values[name+"_rel"]=torch.linalg.vector_norm(diff).item()/max(1.,torch.linalg.vector_norm(target).item())
            values[name+"_max"]=diff.abs().max().item()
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
