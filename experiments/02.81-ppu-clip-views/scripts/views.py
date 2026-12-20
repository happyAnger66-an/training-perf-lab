"""Clip an equal partition of an existing continuous gradient with one global norm."""
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.79-ppu-clip-foreach/scripts"))
from shared import Case as Original,init,timing

MODES=("native","single","flat","custom")
CASES=("p1","p4","p16","p64","p256")
T,H,O=512,4096,4096


def stages(case):
    return ("post","chain")


class Case(Original):
    def __init__(self,lib,case,seed):
        super().__init__(lib,"outlier",seed)
        self.p=int(case[1:])
        self.params=[]
        for i,view in enumerate(self.d.chunk(self.p)):
            assert view.is_contiguous() and view.data_ptr()==self.d.data_ptr()+4*i*H*(O//self.p)
            param=torch.nn.Parameter(torch.empty_like(view))
            param.grad=view
            self.params.append(param)
        assert sum(x.grad.numel() for x in self.params)==self.d.numel()

    def launch(self,mode,stage):
        if stage=="chain":
            self.lib.gemm(*self.args)
        if mode=="custom":
            self.lib.inplace(0,0,*self.post)
        else:
            self.total=torch.nn.utils.clip_grad_norm_(
                [self.param] if mode=="flat" else self.params,8192.,norm_type=2.,
                error_if_nonfinite=False,foreach=None if mode=="native" else False)

    def verify(self,mode,stage):
        assert all(a.grad.data_ptr()==b.data_ptr() for a,b in zip(self.params,self.d.chunk(self.p)))
        return dict(parts=self.p,**super().verify(mode,stage))


def bench(out,seed):
    rng=random.Random(seed)
    lib=init(out)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in rng.sample(CASES,len(CASES)):
            c=Case(lib,case,seed)
            items=list(itertools.product(MODES,stages(case)))
            for i in range(1,6):
                rng.shuffle(items)
                for mode,stage in items:
                    row=dict(case=case,mode=mode,stage=stage,seed=seed,round=i,batch=1)
                    if i==1:
                        c.clear(stage)
                        c.launch(mode,stage)
                        row.update(c.verify(mode,stage))
                    row["us"]=timing(c,mode,stage)
                    print(json.dumps(row),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
