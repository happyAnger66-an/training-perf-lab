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

MODES=("base","tail64","both64","strict")
# Values are chosen near BF16 boundaries; this is a stress set, not a frequency estimate.
LAYOUTS={"packed":(1,29377090,8192),"isolated":(1,29377090,8192),
         "tie3":(3,16646905,0),"tie17":(17,16646907,0),"control":(3,16646649,0)}
CASES=tuple(LAYOUTS)
REFS={k:math.sqrt(v*v*n+b*b) for k,(v,n,b) in LAYOUTS.items()}


def init(out):
    lib=clip.init(out)
    lib.stress.argtypes=[ct.c_int]*3+[ct.c_void_p]*5
    lib.stress.restype=None
    return lib


def stages(case):
    return ("norm","post")


def direct_bits(value):
    # Single round to BF16 from binary64. Inputs here are zero or BF16-normal.
    if value==0:
        return 0
    assert 2.**-126<=value<2.**127
    bits=struct.unpack(">Q",struct.pack(">d",value))[0]
    top=(bits>>45)-((1023-127)<<7)
    tail=bits&((1<<45)-1)
    return top+int(tail>(1<<44) or (tail==(1<<44) and top&1))


class Case:
    def __init__(self,lib,case):
        self.lib,self.case=lib,case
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

    def launch(self,mode,stage):
        self.lib.stress(MODES.index(mode),int(stage!="norm"),*self.post)

    def verify(self,mode,stage):
        assert torch.equal(self.d.cpu().view(torch.int32),self.ref.view(torch.int32))
        s,n=self.scale.item(),self.norm.item()
        assert 0<s<=1 and abs(s/self.ideal-1)<=1e-5 and abs(n/self.r-1)<=1e-5,(self.case,mode,stage,s,n,self.ideal,self.r)
        strict=mode=="strict"
        if strict:
            assert self.work[-1].item()==self.ideal
        if stage=="norm":
            self.launch(mode,"post")
        got=self.lo.cpu().view(torch.int16)
        if strict:
            assert torch.equal(got,self.fp64[self.ref.long()])
            actual=self.fp64
        else:
            assert torch.equal(got,(self.ref*s).bfloat16().view(torch.int16))
            actual=(self.v*s).bfloat16().view(torch.int16)
        def mismatches(a,b):
            return self.hist[a!=b].sum().item()
        return dict(checked=self.ref.numel(),ref=self.r,norm=n,scale=s,ideal32=self.ideal32,
                    vs32=mismatches(actual,self.fp32),vs64=mismatches(actual,self.fp64),
                    double_round=mismatches(self.fp32,self.fp64),actual_bad=0)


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
