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

MODES=("native","base","both","join","table","combo")
CASES=("gauss","outlier","small")


def init(out):
    lib=setup(out)
    lib.fill_table.argtypes=[ct.c_void_p]
    lib.fill_table.restype=None
    lib.scheduled.argtypes=[ct.c_int]*2+[ct.c_void_p]*12
    lib.scheduled.restype=None
    return lib


class Case(Base):
    def __init__(self,lib,case,seed):
        super().__init__(lib,case,seed)
        self.low=torch.empty_like(self.lo)
        self.ref_low=self.targets[0].float().bfloat16().view(torch.int16)
        self.table=self.d.new_empty(256,2)
        self.lib.fill_table(self.table.data_ptr())
        self.plan=(*self.adam_args,self.low.data_ptr(),self.table.data_ptr())

    def clear(self,stage):
        super().clear(stage)
        self.low.fill_(float("nan"))

    def launch(self,mode,stage):
        if mode=="native":
            super().launch(mode,stage)
            self.low.copy_(self.w)
        else:
            if stage=="chain":
                self.lib.gemm(*self.args)
            self.lib.scheduled(MODES.index(mode)-1,*self.plan)

    def verify(self,mode,stage):
        values=super().verify(mode,stage)
        got=self.low.cpu().view(torch.int16)
        weights=self.w.cpu()
        assert torch.equal(got,weights.bfloat16().view(torch.int16))
        paired=mode in ("join","table","combo")
        values.update(low_diff=int((got!=self.ref_low).sum()),low_self=0,paired=int(paired))
        if paired:
            outputs=(*self.tensors,self.d,self.low)
            saved=[x.clone() for x in outputs]
            self.clear(stage)
            self.launch("both",stage)
            for x,y in zip(outputs,saved):
                assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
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
