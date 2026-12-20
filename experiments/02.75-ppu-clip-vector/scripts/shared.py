"""Precision and latency of a two-stage norm, clip scale, and BF16 output."""
import ctypes as ct
import itertools
import json
import math
from pathlib import Path
import random
import struct
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.47-ppu-dw-clip/scripts"))
import clip

MODES=("base","both64","guarded","wide8","wide16")
# Values are chosen near BF16 boundaries; this is a stress set, not a frequency estimate.
LAYOUTS={"packed":(1,29377090,8192),"isolated":(1,29377090,8192),
         "tie3":(3,16646905,0),"tie17":(17,16646907,0),"control":(3,16646649,0)}
CASES=("mixed","equal",*LAYOUTS)
REFS={k:math.sqrt(v*v*n+b*b) for k,(v,n,b) in LAYOUTS.items()}
REFS.update(mixed=2967668.1814515586,equal=5932945.116154034)


def init(out):
    lib=clip.init(out)
    lib.vector_post.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    lib.vector_post.restype=None
    return lib


def stages(case):
    return ("post","chain") if case in ("mixed","equal") else ("post",)


def direct_bits(value):
    # Single round to BF16 from binary64. Inputs here are zero or BF16-normal.
    if value==0:
        return 0
    assert 2.**-126<=value<2.**127
    bits=struct.unpack(">Q",struct.pack(">d",value))[0]
    top=(bits>>45)-((1023-127)<<7)
    tail=bits&((1<<45)-1)
    return top+int(tail>(1<<44) or (tail==(1<<44) and top&1))


def inputs(case):
    t,h=1024,4096
    def sample(rows,cols):
        return torch.randint(0,2,(rows,cols),dtype=torch.int32).float()*2-1
    if case=="mixed":
        torch.manual_seed(42)
        widths=(128,)*16+(4096,)+(128,)*16
        u=[sample(t,256) for _ in widths]
        q=[sample(256,w) for w in widths]
        x=sample(t,h)
        g=torch.cat([a@b for a,b in zip(u,q)],dim=1)
    else:
        torch.manual_seed(142)
        u=sample(4*t,1024).view(4,t,1024)
        q=sample(4*1024,2048).view(4,1024,2048)
        x=sample(t,h)
        g=torch.bmm(u,q).transpose(0,1).reshape(t,8192)
    return g.bfloat16(),x.bfloat16()


class Case:
    def __init__(self,lib,case):
        self.lib,self.case=lib,case
        self.d=torch.empty((8192,4096),dtype=torch.float32,device="cuda")
        if case in ("mixed","equal"):
            g,x=inputs(case)
            self.g,self.x=g.cuda(),x.cuda()
            self.args=(1024,4096,8192,self.g.data_ptr(),self.x.data_ptr(),self.d.data_ptr())
            gt=torch.empty((8192,1024),device="cuda",dtype=torch.bfloat16)
            lib.reference(*self.args[:-1],gt.data_ptr(),self.d.data_ptr())
            self.ref=self.d.cpu()
            idx=random.Random(42).sample(range(self.ref.numel()),257)
            a,b=[i//4096 for i in idx],[i%4096 for i in idx]
            assert torch.equal(self.ref[a,b].double(),(g[:,a].double()*x[:,b].double()).sum(0))
            self.d.fill_(float("nan"))
            lib.gemm(*self.args)
            assert torch.equal(self.d.cpu().view(torch.int32),self.ref.view(torch.int32))
        else:
            value,n,spike=LAYOUTS[case]
            self.ref=torch.zeros((8192,4096),dtype=torch.float32)
            flat=self.ref.view(-1)
            if case=="isolated":
                # Leave the first 1024 elements of each 4M-element stripe to CTA zero.
                stripes=flat.view(8,-1)
                q,r=divmod(n,8)
                stripes[:,1024:1024+q]=value
                stripes[:r,1024+q]=value
                flat[0]=spike
            else:
                flat[1:n+1]=value
                flat[0]=spike
            self.d=self.ref.cuda()
        self.r=math.sqrt(self.ref.double().square().sum().item())
        assert self.r==REFS[case]
        self.ideal=min(1.,8192./(self.r+1e-6))
        self.ideal32=torch.tensor(self.ideal,dtype=torch.float32).item()
        self.lo=torch.empty_like(self.d,dtype=torch.bfloat16)
        self.work=self.d.new_empty(4097,dtype=torch.float64)
        self.norm,self.scale=self.d.new_empty(()),self.d.new_empty(())
        self.post=(self.d.numel(),self.d.data_ptr(),self.lo.data_ptr(),self.work.data_ptr(),
                   self.norm.data_ptr(),self.scale.data_ptr())
        # Exact integer gradients let us evaluate all rounding paths by magnitude.
        self.hist=torch.bincount(self.ref.abs().long().view(-1))
        self.v=torch.arange(len(self.hist),dtype=torch.float32)
        self.fp32=(self.v*self.ideal32).bfloat16().view(torch.int16)
        self.fp64=torch.tensor([direct_bits(i*self.ideal) for i in range(len(self.hist))],dtype=torch.int16)

    def clear(self,stage):
        self.norm.fill_(float("nan"))
        self.scale.fill_(float("nan"))
        self.lo.fill_(float("nan"))
        self.work[-1].fill_(float("nan"))

        if stage=="chain":
            self.d.fill_(float("nan"))

    def launch(self,mode,stage):
        if stage=="chain":
            self.lib.gemm(*self.args)
        self.lib.vector_post(MODES.index(mode),*self.post)

    def verify(self,mode,stage):
        assert torch.equal(self.d.cpu().view(torch.int32),self.ref.view(torch.int32))
        s,n=self.scale.item(),self.norm.item()
        assert 0<s<=1 and abs(s/self.ideal-1)<=1e-5 and abs(n/self.r-1)<=1e-5
        got=self.lo.cpu().view(torch.int16)
        if mode in ("base","both64"):
            assert torch.equal(got,(self.ref*s).bfloat16().view(torch.int16))
            actual=(self.v*s).bfloat16().view(torch.int16)
        else:
            assert s==self.ideal32 and self.work[-1].item()==self.ideal
            for a,b in zip(self.ref.split(512),got.split(512)):
                expected=self.fp64[a.abs().long()] | (a.signbit().to(torch.int16)<<15)
                assert torch.equal(expected,b)
            actual=self.fp64
        delta=self.hist[self.fp32!=self.fp64].sum().item()
        tail=(self.v*self.ideal32).view(torch.int32)&65535
        hits=self.hist[(tail>=32766)&(tail<=32770)].sum().item()
        return dict(checked=self.ref.numel(),ref=self.r,norm=n,scale=s,ideal32=self.ideal32,
                    vs32=self.hist[actual!=self.fp32].sum().item(),vs64=self.hist[actual!=self.fp64].sum().item(),double_round=delta,actual_bad=0,near=hits)


def bench(out,seed):
    rng=random.Random(seed)
    lib=init(out)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in rng.sample(CASES,len(CASES)):
            c=Case(lib,case)
            items=list(itertools.product(MODES,stages(case)))
            for i in range(1,6):
                rng.shuffle(items)
                for mode,stage in items:
                    row=dict(case=case,mode=mode,stage=stage,seed=seed,round=i,batch=2)
                    if i==1:
                        c.clear(stage)
                        c.launch(mode,stage)
                        row.update(c.verify(mode,stage))
                    row["us"]=clip.timing(lambda:c.launch(mode,stage),batch=2)
                    print(json.dumps(row),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
