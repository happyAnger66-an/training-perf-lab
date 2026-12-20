"""Single-tensor gradient clipping without a host read of the scale."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.45-ppu-dw-norm/scripts"))
import bench as base

MODES,DISTS,SIZES=base.MODES,base.DISTS,base.SIZES
timing=base.timing


def init(out):
    lib=base.init(out)
    lib.clip.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    lib.clip.restype=None
    return lib


class Case(base.Case):
    def __init__(self,*args):
        super().__init__(*args)
        self.scale=self.norm.new_empty(())
        self.clip_args=(*self.post_args,self.scale.data_ptr())
        self.ideal=min(1.,8192/(self.ref_norm+1e-6))
        self.ref_lo=(self.ref*self.ideal).bfloat16().view(torch.int16)

    def poison(self,full):
        self.scale.fill_(float("nan"))
        super().poison(full)

    def launch(self,mode,full):
        if full:
            self.lib.gemm(*self.gemm_args)
        if mode=="fused":
            self.lib.clip(1,*self.clip_args)
            return
        if mode=="torch":
            torch.linalg.vector_norm(self.d,out=self.norm)
        else:
            self.lib.clip(0,*self.clip_args)
        torch.add(self.norm,1.e-6,out=self.scale)
        self.scale.reciprocal_().mul_(8192.).clamp_max_(1.)
        if mode=="torch":
            torch.mul(self.d,self.scale,out=self.lo)
        else:
            self.lib.clip(2,*self.clip_args)

    def check(self):
        assert torch.equal(self.ref.view(torch.int32),self.d.cpu().view(torch.int32))
        s=self.scale.item()
        value=self.norm.item()
        assert 0<s<=1 and abs(s/self.ideal-1)<=1e-5
        assert self.ref_norm>0 and abs(value/self.ref_norm-1)<=1e-5
        got=self.lo.cpu().view(torch.int16)
        assert torch.equal((self.ref*s).bfloat16().view(torch.int16),got)
        return dict(checked=self.d.numel(),ref=self.ref_norm,norm=value,cpu=257,scale=s,
                    changed=(self.ref_lo!=got).sum().item())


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
