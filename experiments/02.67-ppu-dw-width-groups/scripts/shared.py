"""Group independent branches by width while preserving logical column order."""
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
WIDTHS={
    3:(2048,4096,2048),
    7:(128,4096,1024,256,2048,512,128),
    33:(128,)*16+(4096,)+(128,)*16,
}
PARTS=tuple(WIDTHS)
MODES=("direct","groups","hybrid")


def init(out):
    lib=clip.init(out)
    lib.produce.argtypes=[ct.c_int]*4+[ct.c_void_p]*3
    lib.produce.restype=None
    lib.width_group.argtypes=[ct.c_int]*4+[ct.c_void_p]
    lib.width_group.restype=None
    return lib


class Case(clip.Case):
    def __init__(self,lib,t,l,p,seed):
        torch.manual_seed(seed)
        rng=random.Random(seed)
        h,o=4096,8192
        def sample(rows,cols):
            return torch.randint(0,2,(rows,cols),dtype=torch.int32).float()*2-1
        widths=WIDTHS[p]
        assert sum(widths)==o and len(widths)==p
        u=[sample(t,l) for _ in widths]
        q=[sample(l,w) for w in widths]
        x=sample(t,h)
        g=torch.cat([a@b for a,b in zip(u,q)],dim=1).bfloat16().float()
        self.u=[a.bfloat16().cuda() for a in u]
        self.q=[b.bfloat16().cuda() for b in q]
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
        self.storage=torch.full((t*o+256,),-7776.,dtype=torch.bfloat16,device="cuda")
        self.packed=self.storage[128:-128].view(t,o)
        self.packed_args=(*self.gemm_args[:3],self.packed.data_ptr(),*self.gemm_args[4:])
        views=self.packed.split(widths,dim=1)
        self.tables=[]
        self.paths={mode:[] for mode in MODES}
        self.widths=widths
        for i,w in enumerate(widths):
            assert views[i].data_ptr()==self.packed.data_ptr()+2*sum(widths[:i])
            args=(t,l,w,o,self.u[i].data_ptr(),self.q[i].data_ptr(),views[i].data_ptr())
            self.paths["direct"].append((lib.produce,args))
        for w in dict.fromkeys(widths):
            idx=[i for i,col in enumerate(widths) if col==w]
            addrs=[[arr[i].data_ptr() for i in idx] for arr in (self.q,self.u,views)]
            table=torch.tensor(addrs,dtype=torch.int64,device="cuda")
            self.tables.append((table,addrs))
            call=(lib.width_group,(t,l,len(idx),w,table.data_ptr()))
            self.paths["groups"].append(call)
            self.paths["hybrid"].append(call if len(idx)>1 else self.paths["direct"][idx[0]])

    def clear(self,mode,full):
        self.packed.fill_(float("nan"))
        self.poison(True)

    def consume(self,mode):
        self.lib.gemm(*self.packed_args)
        self.lib.clip(1,*self.clip_args)

    def launch(self,mode,full):
        for fn,args in self.paths[mode]:
            fn(*args)
        if full:
            self.consume(mode)

    def verify(self,mode):
        assert torch.equal(self.packed.view(torch.int16),self.g.view(torch.int16))
        v=self.storage
        assert (v[:128]==-7776.).all() and (v[-128:]==-7776.).all()
        assert all(table.cpu().tolist()==addrs for table,addrs in self.tables)
        return dict(g_checked=self.g.numel(),ld=8192,widths=self.widths,
                    launches=len(self.paths[mode]),guard=256,**self.check())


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
