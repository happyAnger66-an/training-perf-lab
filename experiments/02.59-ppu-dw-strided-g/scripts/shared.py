"""Compare separate and column-strided producers of a shared gradient."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.47-ppu-dw-clip/scripts"))
import clip

TS=(256,1024)
LS=(256,1024)
PARTS=(4,16,64)
MODES=("split","wide","pack","direct")


def init(out):
    lib=clip.init(out)
    lib.produce.argtypes=[ct.c_int]*4+[ct.c_void_p]*3
    lib.produce.restype=None
    return lib


class Case(clip.Case):
    def __init__(self,lib,t,l,p,seed):
        torch.manual_seed(seed)
        rng=random.Random(seed)
        h,o=4096,8192
        def sample(rows,cols):
            return torch.randint(0,2,(rows,cols),dtype=torch.int32).float()*2-1
        u,q,x=sample(t,l),sample(l,o),sample(t,h)
        g=(u@q).bfloat16().float()
        self.u,self.q=u.bfloat16().cuda(),q.bfloat16().cuda()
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
        self.packed=torch.empty_like(self.g)
        self.qs=[a.contiguous() for a in self.q.chunk(p,dim=1)]
        self.gs=[torch.empty_like(a,memory_format=torch.contiguous_format) for a in self.g.chunk(p,dim=1)]
        self.args=[(t,h,o//p,a.data_ptr(),self.x.data_ptr(),d.data_ptr())
                   for a,d in zip(self.gs,self.d.chunk(p))]
        self.packed_args=(*self.gemm_args[:3],self.packed.data_ptr(),*self.gemm_args[4:])
        self.wide=[(t,l,o,o,self.u.data_ptr(),self.q.data_ptr(),self.packed.data_ptr())]
        def make_args(views):
            return [(t,l,o//p,a.stride(0),self.u.data_ptr(),q.data_ptr(),a.data_ptr())
                    for q,a in zip(self.qs,views)]
        separate=make_args(self.gs)
        direct=make_args(self.packed.chunk(p,dim=1))
        assert all(a[3]==o//p for a in separate) and all(a[3]==o for a in direct)
        self.upstream=dict(split=separate,pack=separate,direct=direct,wide=self.wide)

    def clear(self,mode,full):
        self.packed.fill_(float("nan"))
        for g in self.gs:
            g.fill_(float("nan"))
        self.poison(True)

    def consume(self,mode):
        if mode=="split":
            for args in self.args:
                self.lib.gemm(*args)
        else:
            self.lib.gemm(*self.packed_args)
        self.lib.clip(1,*self.clip_args)

    def launch(self,mode,full):
        for args in self.upstream[mode]:
            self.lib.produce(*args)
        if mode=="pack":
            torch.cat(self.gs,dim=1,out=self.packed)
        if full:
            self.consume(mode)

    def verify(self,mode):
        got=torch.cat(self.gs,dim=1) if mode=="split" else self.packed
        assert torch.equal(got.view(torch.int16),self.g.view(torch.int16))
        return dict(g_checked=got.numel(),ld=self.upstream[mode][0][3],**self.check())


def bench(out,seed):
    rng=random.Random(seed)
    lib=init(out)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for t,l,p in rng.sample(list(itertools.product(TS,LS,PARTS)),len(TS)*len(LS)*len(PARTS)):
            c=Case(lib,t,l,p,seed)
            modes=list(itertools.product(MODES,(True,False)))
            for i in range(1,6):
                rng.shuffle(modes)
                for mode,full in modes:
                    row=dict(t=t,l=l,h=4096,o=8192,p=p,seed=seed,version=130000,dist="sign",
                             mode=mode,full=full,batch=2,round=i)
                    if i==1:
                        c.clear(mode,full)
                        c.launch(mode,full)
                        if not full:
                            c.consume(mode)
                        row.update(c.verify(mode))
                    row["us"]=clip.timing(lambda:c.launch(mode,full),batch=2)
                    print(json.dumps(row),file=f,flush=True)
            print(t,l,p,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
