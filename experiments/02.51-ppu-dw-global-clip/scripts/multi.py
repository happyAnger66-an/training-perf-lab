"""Independent projections with a shared L2 clipping coefficient."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.47-ppu-dw-clip/scripts"))
import clip

PARTS=(1,4,16,64)
MODES=("torch","loop","flat","table")


def init(out):
    lib=clip.init(out)
    lib.table_clip.argtypes=[ct.c_int]*2+[ct.c_void_p]*5
    lib.table_clip.restype=None
    return lib


class Case(clip.Case):
    def __init__(self,lib,p,seed):
        assert p in PARTS
        torch.manual_seed(seed)
        super().__init__(lib,8192,"standard",random.Random(seed))
        self.p=p
        self.gs=[a.clone(memory_format=torch.contiguous_format) for a in self.g.chunk(p,dim=1)]
        self.parts=[torch.empty_like(a) for a in self.d.chunk(p)]
        self.outs=[torch.empty_like(a) for a in self.lo.chunk(p)]
        self.partial=self.d.new_empty(p)
        self.norms=list(self.partial.unbind()) if p>1 else [self.norm]
        per=self.d.numel()//p
        for arr in (self.gs,self.parts,self.outs):
            assert all(a.is_contiguous() and a.data_ptr()%16==0 for a in arr)
        self.tables=[torch.tensor([a.data_ptr() for a in arr],dtype=torch.int64,device="cuda")
                     for arr in (self.parts,self.outs)]
        self.table_args=(p,per,*(a.data_ptr() for a in self.tables),
                         self.scratch.data_ptr(),self.norm.data_ptr(),self.scale.data_ptr())
        self.clip_parts=[(per,d.data_ptr(),y.data_ptr(),self.scratch.data_ptr(),n.data_ptr(),
                          self.scale.data_ptr()) for d,y,n in zip(self.parts,self.outs,self.norms)]
        def make_args(group):
            return [(256,4096,8192//p,g.data_ptr(),self.x.data_ptr(),d.data_ptr())
                    for g,d in zip(self.gs,group)]
        self.args={False:make_args(self.parts),True:make_args(self.d.chunk(p))}
        self.products(False)
        self.products(True)
        norms=[torch.linalg.vector_norm(r.double()).item() for r in self.ref.chunk(p)]
        self.local_norm=sum((v*min(1.,8192/(v+1.e-6)))**2 for v in norms)**.5

    def products(self,flat):
        for args in self.args[flat]:
            self.lib.gemm(*args)

    def clear(self,mode,full):
        flat=mode=="flat"
        self.scale.fill_(float("nan"))
        self.norm.fill_(float("nan"))
        self.partial.fill_(float("nan"))
        self.scratch.fill_(float("nan"))
        for y in ([self.lo] if flat else self.outs):
            y.fill_(float("nan"))
        if full:
            for d in ([self.d] if flat else self.parts):
                d.fill_(float("nan"))
        torch.cuda.synchronize()

    def launch(self,mode,full):
        if full:
            self.products(mode=="flat")
        if mode=="flat":
            self.lib.clip(1,*self.clip_args)
            return
        if mode=="table":
            self.lib.table_clip(*self.table_args)
            return
        if mode=="torch":
            for d,n in zip(self.parts,self.norms):
                torch.linalg.vector_norm(d,out=n)
        else:
            for args in self.clip_parts:
                self.lib.clip(0,*args)
        if self.p>1:
            torch.linalg.vector_norm(self.partial,out=self.norm)
        torch.add(self.norm,1.e-6,out=self.scale)
        self.scale.reciprocal_().mul_(8192.).clamp_max_(1.)
        if mode=="torch":
            for d,y in zip(self.parts,self.outs):
                torch.mul(d,self.scale,out=y)
        else:
            for args in self.clip_parts:
                self.lib.clip(2,*args)

    def verify(self,mode):
        if mode!="flat":
            torch.cat(self.parts,out=self.d)
            torch.cat(self.outs,out=self.lo)
        return dict(**self.check(),local_norm=self.local_norm)


def bench(out,seed):
    rng=random.Random(seed)
    lib=init(out)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for p in rng.sample(PARTS,len(PARTS)):
            c=Case(lib,p,seed)
            modes=list(itertools.product(MODES,(True,False)))
            for i in range(1,6):
                rng.shuffle(modes)
                for mode,full in modes:
                    row=dict(t=256,h=4096,o=8192,p=p,seed=seed,version=130000,dist="standard",
                             mode=mode,full=full,batch=2,round=i)
                    if i==1:
                        c.clear(mode,full)
                        c.launch(mode,full)
                        row.update(c.verify(mode))
                    row["us"]=clip.timing(lambda:c.launch(mode,full),batch=2)
                    print(json.dumps(row),file=f,flush=True)
            print(p,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
