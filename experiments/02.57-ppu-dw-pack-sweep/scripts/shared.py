"""Sweep K and projector count for a fixed gradient size with shared X."""
import itertools
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.47-ppu-dw-clip/scripts"))
import clip

init=clip.init
TS=(128,256,512,1024)
PARTS=(4,8,16,32,64)
MODES=("split","joint","pack")


class Case(clip.Case):
    def __init__(self,lib,t,p,seed):
        torch.manual_seed(seed)
        rng=random.Random(seed)
        h,o=4096,8192
        def sample(cols):
            return torch.randint(-8,9,(t,cols),dtype=torch.int32).float()/8
        g,x=sample(o),sample(h)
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
        self.scale=self.norm.new_empty(())
        self.clip_args=(*self.post_args,self.scale.data_ptr())
        self.ideal=min(1.,8192/(self.ref_norm+1e-6))
        self.ref_lo=(self.ref*self.ideal).bfloat16().view(torch.int16)
        self.gs=[a.contiguous() for a in self.g.chunk(p,dim=1)]
        self.args=[(t,h,o//p,a.data_ptr(),self.x.data_ptr(),d.data_ptr())
                   for a,d in zip(self.gs,self.d.chunk(p))]
        self.packed=torch.empty_like(self.g)
        self.packed_args=(*self.gemm_args[:3],self.packed.data_ptr(),*self.gemm_args[4:])

    def clear(self,mode,full):
        self.packed.fill_(float("nan"))
        self.poison(True)

    def launch(self,mode,full):
        if mode=="split":
            for args in self.args:
                self.lib.gemm(*args)
        elif mode=="pack":
            torch.cat(self.gs,dim=1,out=self.packed)
            self.lib.gemm(*self.packed_args)
        else:
            assert mode=="joint"
            self.lib.gemm(*self.gemm_args)
        if full:
            self.lib.clip(1,*self.clip_args)

    def verify(self,mode):
        if mode=="pack":
            assert torch.equal(self.packed.view(torch.int16),self.g.view(torch.int16))
        return self.check()


def bench(out,seed):
    rng=random.Random(seed)
    lib=init(out)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for t,p in rng.sample(list(itertools.product(TS,PARTS)),len(TS)*len(PARTS)):
            c=Case(lib,t,p,seed)
            modes=list(itertools.product(MODES,(True,False)))
            for i in range(1,6):
                rng.shuffle(modes)
                for mode,full in modes:
                    row=dict(t=t,h=4096,o=8192,p=p,seed=seed,version=130000,dist="standard",
                             mode=mode,full=full,batch=2,round=i)
                    if i==1:
                        c.clear(mode,full)
                        c.launch(mode,full)
                        if not full:
                            lib.clip(1,*c.clip_args)
                        row.update(c.verify(mode))
                    row["us"]=clip.timing(lambda:c.launch(mode,full),batch=2)
                    print(json.dumps(row),file=f,flush=True)
            print(t,p,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
