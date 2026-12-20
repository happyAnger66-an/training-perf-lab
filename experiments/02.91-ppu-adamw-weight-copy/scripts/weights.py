"""Publish updated weights while preserving the original gradient contract."""
import ctypes as ct
import itertools
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.89-ppu-clip-adamw/scripts"))
from adam import Case as Base,init as setup,timing,stages

MODES=("native","separate","produce")
CASES=("gauss","outlier","small")


def init(out):
    lib=setup(out)
    lib.publish.argtypes=[ct.c_int]+[ct.c_void_p]*11
    lib.publish.restype=None
    return lib


class Case(Base):
    def __init__(self,lib,case,seed):
        super().__init__(lib,case,seed)
        self.low=torch.empty_like(self.lo)
        self.ref_low=self.targets[0].float().bfloat16().view(torch.int16)
        self.publish_args=(*self.adam_args,self.low.data_ptr())

    def clear(self,stage):
        super().clear(stage)
        self.low.fill_(float("nan"))

    def launch(self,mode,stage):
        if mode=="produce":
            if stage=="chain":
                self.lib.gemm(*self.args)
            self.lib.publish(*self.publish_args)
        else:
            super().launch("native" if mode=="native" else "fused",stage)
            self.low.copy_(self.w)

    def verify(self,mode,stage):
        values=super().verify(mode,stage)
        got=self.low.cpu().view(torch.int16)
        weights=self.w.cpu()
        assert torch.equal(got,weights.bfloat16().view(torch.int16))
        values.update(low_diff=int((got!=self.ref_low).sum()),low_self=0,paired=int(mode=="produce"))
        if mode=="produce":
            # Repeat the separate version outside the measured interval.
            self.clear(stage)
            self.launch("separate",stage)
            assert torch.equal(weights.view(torch.int32),self.w.cpu().view(torch.int32))
            assert torch.equal(got,self.low.cpu().view(torch.int16))
        return values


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
