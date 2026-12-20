"""Independent projections with a shared L2 clipping coefficient."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.51-ppu-dw-global-clip/scripts"))
import multi

init,PARTS=multi.init,multi.PARTS
MODES=("split","joint","pack")


class Case(multi.Case):
    def __init__(self,*args):
        super().__init__(*args)
        self.packed=torch.empty_like(self.g)
        self.packed_args=(*self.gemm_args[:3],self.packed.data_ptr(),*self.gemm_args[4:])

    def clear(self,mode,full):
        self.packed.fill_(float("nan"))
        super().clear("flat",True)

    def launch(self,mode,full):
        if mode=="split":
            self.products(True)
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
                        if not full:
                            lib.clip(1,*c.clip_args)
                        row.update(c.verify(mode))
                    row["us"]=multi.clip.timing(lambda:c.launch(mode,full),batch=2)
                    print(json.dumps(row),file=f,flush=True)
            print(p,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
