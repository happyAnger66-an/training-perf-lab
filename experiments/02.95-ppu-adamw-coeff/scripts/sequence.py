"""Compare matched device coefficients with and without a separate bias kernel."""
import ctypes as ct
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.93-ppu-adamw-drift/scripts"))
from drift import Sequence as Original,init as setup,relative

MODES=("base","both","join","table","combo")
CASES=("cold","warm")
STEPS=(1,2,8,32,128)
T,H,O=128,512,256


def init(out):
    lib=setup(out)
    lib.fill_table.argtypes=[ct.c_void_p]
    lib.fill_table.restype=None
    lib.scheduled.argtypes=[ct.c_int]*2+[ct.c_void_p]*12
    lib.scheduled.restype=None
    return lib


class Sequence(Original):
    def __init__(self,lib,seed,case):
        super().__init__(lib,seed,case)
        self.table=self.d.new_empty(256,2)
        self.lib.fill_table(self.table.data_ptr())
        self.plan=(*self.args,self.table.data_ptr())

    def update(self,mode):
        self.lib.scheduled(MODES.index(mode),*self.plan)

    def verify(self,mode):
        checks=super().verify(mode)
        if mode in ("join","table","combo"):
            saved=[x.clone() for x in (*self.states,self.d,self.low)]
            self.reset()
            self.run("both")
            for x,y in zip((*self.states,self.d,self.low),saved):
                assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
        return checks


def bench(out,seed):
    torch.set_num_threads(2)
    lib=init(out)
    rng=random.Random(seed)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in rng.sample(CASES,len(CASES)):
            c=Sequence(lib,seed,case)
            for i in range(1,6):
                for mode in rng.sample(MODES,len(MODES)):
                    row=dict(seed=seed,case=case,mode=mode,round=i,batch=128,us=[])
                    if i==1:
                        row["checks"]=c.verify(mode)
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    c.reset()
                    c.run(mode)
                    torch.cuda.synchronize()
                    for _ in range(3):
                        c.reset()
                        a.record()
                        c.run(mode)
                        b.record()
                        b.synchronize()
                        assert c.step.item()==128+c.offset
                        row["us"].append(a.elapsed_time(b)*1000/128)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
