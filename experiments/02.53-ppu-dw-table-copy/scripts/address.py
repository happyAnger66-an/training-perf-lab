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

PARTS=multi.PARTS
MODES=("table","args","u2","u1","u4")


def init(out):
    lib=multi.init(out)
    lib.variant.argtypes=[ct.c_int,ct.c_void_p]+[ct.c_int]*2+[ct.c_void_p]*5
    lib.variant.restype=None
    return lib


class Case(multi.Case):
    def __init__(self,*args):
        super().__init__(*args)
        self.addresses=(ct.c_void_p*128)()
        for i in range(self.p):
            self.addresses[i]=self.parts[i].data_ptr()
            self.addresses[64+i]=self.outs[i].data_ptr()

    def launch(self,mode,full):
        if full:
            self.products(False)
        self.lib.variant(MODES.index(mode),self.addresses,*self.table_args)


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
                        row.update(c.verify(mode))
                    row["us"]=multi.clip.timing(lambda:c.launch(mode,full),batch=2)
                    print(json.dumps(row),file=f,flush=True)
            print(p,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
