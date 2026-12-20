"""Batched gradient producers with independent inputs and three output layouts."""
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
MODES=("direct","reorder","interleave")


def init(out):
    lib=clip.init(out)
    lib.produce.argtypes=[ct.c_int]*4+[ct.c_void_p]*3
    lib.produce.restype=None
    lib.batched.argtypes=[ct.c_int]*5+[ct.c_void_p]*3
    lib.batched.restype=None
    return lib


class Case(clip.Case):
    def __init__(self,lib,t,l,p,seed):
        torch.manual_seed(seed)
        rng=random.Random(seed)
        h,o=4096,8192
        def sample(rows,cols):
            return torch.randint(0,2,(rows,cols),dtype=torch.int32).float()*2-1
        w=o//p
        u,q,x=sample(p*t,l).view(p,t,l),sample(p*l,w).view(p,l,w),sample(t,h)
        g=torch.bmm(u,q).transpose(0,1).reshape(t,o).bfloat16().float()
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
        self.p,self.t,self.w=p,t,w
        self.storage=[torch.full((t*o+256,),-7776.,dtype=torch.bfloat16,device="cuda") for _ in range(2)]
        self.packed=self.storage[0][128:-128].view(t,o)
        self.tmp=self.storage[1][128:-128].view(p,t,w)
        self.src=self.tmp.transpose(0,1)
        self.dst=self.packed.view(t,p,w)
        self.packed_args=(*self.gemm_args[:3],self.packed.data_ptr(),*self.gemm_args[4:])
        self.direct=[(t,l,w,o,a.data_ptr(),b.data_ptr(),c.data_ptr())
                     for a,b,c in zip(self.u,self.q,self.packed.chunk(p,dim=1))]
        self.args={m:(t,l,p,w,int(m=="interleave"),self.u.data_ptr(),self.q.data_ptr(),v.data_ptr())
                   for m,v in (("reorder",self.tmp),("interleave",self.packed))}
        assert self.u.is_contiguous() and self.q.is_contiguous()
        assert self.dst.stride()==(o,w,1) and self.src.stride()==(w,t*w,1)

    def clear(self,mode,full):
        self.packed.fill_(float("nan"))
        self.tmp.fill_(float("nan"))
        self.poison(True)

    def consume(self,mode):
        self.lib.gemm(*self.packed_args)
        self.lib.clip(1,*self.clip_args)

    def launch(self,mode,full):
        if mode=="direct":
            for args in self.direct:
                self.lib.produce(*args)
        else:
            self.lib.batched(*self.args[mode])
            if mode=="reorder":
                self.dst.copy_(self.src)
        if full:
            self.consume(mode)

    def verify(self,mode):
        assert torch.equal(self.packed.view(torch.int16),self.g.view(torch.int16))
        for v in self.storage:
            assert (v[:128]==-7776.).all() and (v[-128:]==-7776.).all()
        reorder=mode=="reorder"
        return dict(g_checked=self.g.numel(),ld=self.w if reorder else 8192,
                    stride=self.t*self.w if reorder else self.w,guard=512,**self.check())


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
                    row=dict(t=t,l=l,h=4096,o=8192,p=p,seed=seed,version=130000,dist="independent",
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
