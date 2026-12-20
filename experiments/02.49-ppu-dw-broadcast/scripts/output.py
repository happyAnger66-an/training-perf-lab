"""Isolate the device-scalar broadcast and retain the original FP32 gradient."""
import itertools
import json
from pathlib import Path
import random
import sys

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.47-ppu-dw-clip/scripts"))
import clip

init,DISTS,SIZES=clip.init,clip.DISTS,clip.SIZES
MODES=("torch","stage","vec")


class Case(clip.Case):
    def __init__(self,*args):
        super().__init__(*args)
        self.tmp=torch.empty_like(self.d)
        self.prepare()

    def prepare(self):
        torch.linalg.vector_norm(self.d,out=self.norm)
        torch.add(self.norm,1.e-6,out=self.scale)
        self.scale.reciprocal_().mul_(8192.).clamp_max_(1.)

    def poison(self,full):
        self.tmp.fill_(float("nan"))
        super().poison(full)
        if not full:
            self.prepare()

    def launch(self,mode,full):
        if full:
            self.lib.gemm(*self.gemm_args)
            self.prepare()
        if mode=="torch":
            torch.mul(self.d,self.scale,out=self.lo)
        elif mode=="vec":
            self.lib.clip(2,*self.clip_args)
        else:
            assert mode in ("mul","copy","stage")
            if mode!="copy":
                torch.mul(self.d,self.scale,out=self.tmp)
            if mode!="mul":
                self.lo.copy_(self.tmp)


def bench(out,seed):
    rng=random.Random(seed)
    torch.manual_seed(seed)
    lib=init(out)
    cases=list(itertools.product(SIZES,DISTS))
    rng.shuffle(cases)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for o,dist in cases:
            c=Case(lib,o,dist,rng)
            modes=list(itertools.product(MODES,(True,False)))+[("mul",False),("copy",False)]
            for i in range(1,6):
                rng.shuffle(modes)
                for mode,full in modes:
                    row=dict(t=256,h=4096,o=o,seed=seed,version=130000,dist=dist,
                             mode=mode,full=full,batch=4,round=i)
                    if i==1:
                        c.poison(full)
                    if mode=="copy":
                        c.launch("mul",False)
                    if i==1:
                        c.launch(mode,full)
                        if mode in ("mul","stage","copy"):
                            ref=(c.ref*c.scale.item()).view(torch.int32)
                            assert torch.equal(c.tmp.cpu().view(torch.int32),ref)
                            row["temp_checked"]=c.tmp.numel()
                        if mode=="mul":
                            c.launch("copy",False)
                        row.update(c.check())
                    row["us"]=clip.timing(lambda:c.launch(mode,full))
                    print(json.dumps(row),file=f,flush=True)
            print(o,dist,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
