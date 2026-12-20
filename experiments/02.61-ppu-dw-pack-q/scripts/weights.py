"""Compare writing narrow G slices with assembling Q before the wide producer."""
import itertools
import json
from pathlib import Path
import random
import sys
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.59-ppu-dw-strided-g/scripts"))
from shared import Case as Original,TS,LS,PARTS,init,clip

MODES=("direct","wide","repack")


class Case(Original):
    def __init__(self,lib,t,l,p,seed):
        super().__init__(lib,t,l,p,seed)
        self.assembled=torch.empty_like(self.q)
        args=self.wide[0]
        self.upstream["repack"]=[(*args[:5],self.assembled.data_ptr(),args[-1])]

    def clear(self,mode,full):
        self.assembled.fill_(float("nan"))
        super().clear(mode,full)

    def launch(self,mode,full):
        if mode=="repack":
            torch.cat(self.qs,dim=1,out=self.assembled)
        super().launch(mode,full)

    def verify(self,mode):
        if mode=="repack":
            assert torch.equal(self.assembled.view(torch.int16),self.q.view(torch.int16))
        return dict(q_checked=self.q.numel() if mode=="repack" else 0,**super().verify(mode))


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
