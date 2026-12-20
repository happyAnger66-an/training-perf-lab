"""Replay frozen FP32 gradients to isolate clipping, update and BF16 publication."""
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.101-ppu-train-baselines/scripts"))
from baselines import Sequence as Original,init,MODES,CASES


class Sequence(Original):
    def __init__(self,lib,seed,case):
        super().__init__(lib,seed,case)
        self.reset()
        raw=[]
        for batch in self.batches:
            super().forward_backward(batch)
            raw.append(self.d.clone())
            self.update("combo")
        self.terminal=[t.clone() for t in (*self.states,self.d,self.low)]
        self.batches=raw
        self.reset()

    def forward_backward(self,batch):
        self.d.copy_(batch)

    def verify(self,mode):
        checks=super().verify(mode)
        if mode=="combo":
            for x,y in zip((*self.states,self.d,self.low),self.terminal,strict=True):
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
                    row=dict(seed=seed,case=case,mode=mode,round=i,batch=256,us=[],wall=[])
                    if i==1:
                        row["checks"]=c.verify(mode)
                    a,b=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                    c.reset()
                    c.run(mode)
                    torch.cuda.synchronize()
                    for _ in range(3):
                        c.reset()
                        torch.cuda.synchronize()
                        start=perf_counter_ns()
                        a.record()
                        c.run(mode)
                        b.record()
                        b.synchronize()
                        row["wall"].append((perf_counter_ns()-start)/256000)
                        c.addresses()
                        assert c.step.item()==256+c.offset
                        row["us"].append(a.elapsed_time(b)*1000/256)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
