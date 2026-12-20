"""Train a small linear regressor with feedback from published BF16 weights."""
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.95-ppu-adamw-coeff/scripts"))
from sequence import Sequence as Original,init
from drift import Sequence as Framework

MODES=("native","base","both","combo")
CASES=("linear",)
STEPS=(1,8,32,128,255,256)
T,H,O=128,512,256


class Sequence(Original):
    def __init__(self,lib,seed,case):
        # Reuse state buffers and the exact same optimizer definitions as 02.95.
        super().__init__(lib,seed,"cold")
        torch.manual_seed(seed+1000)
        self.inputs=(torch.randn(10,T,H)*2).bfloat16()
        teacher=(torch.randn(O,H)*.03).bfloat16()
        self.labels=(self.inputs.double()@teacher.double().T).bfloat16()
        self.a,self.y=self.inputs.cuda(),self.labels.cuda()
        self.res=self.low.new_empty(T,O)
        self.batches=[(x,y,(T,H,O,self.res.data_ptr(),x.data_ptr(),self.d.data_ptr()))
                      for x,y in zip(self.a[:8],self.y[:8])]*32
        self.wt=self.low.T
        self.reset()
        self.start=self.losses()[1]

    def losses(self):
        diff=self.inputs.double()@self.low.cpu().double().T-self.labels.double()
        return float(diff[:8].square().mean()),float(diff[8:].square().mean())

    def reset(self):
        super().reset()
        self.low.copy_(self.w)

    def forward_backward(self,batch):
        x,y,args=batch
        torch.mm(x,self.wt,out=self.res)
        self.res.sub_(y)
        self.lib.gemm(*args)

    def update(self,mode):
        if mode=="native":
            Framework.update(self,mode)
        else:
            super().update(mode)

    def run(self,mode):
        for batch in self.batches:
            self.forward_backward(batch)
            self.update(mode)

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
                assert self.step.item()==i
                assert torch.equal(self.low.view(torch.int16),self.w.bfloat16().view(torch.int16))
                assert all(torch.isfinite(t).all() for t in (*self.states,self.d))
                assert self.v.min()>=0
                train,test=self.losses()
                checks.append(dict(i=i,step=int(self.step.item()),checked=self.d.numel(),
                                   start=self.start,train=train,test=test,low_self=0,
                                   ref=norm,norm=float(self.total if mode=="native" else self.norm),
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
                    row=dict(seed=seed,case=case,mode=mode,round=i,batch=256,us=[])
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
                        assert c.step.item()==256+c.offset
                        row["us"].append(a.elapsed_time(b)*1000/256)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
