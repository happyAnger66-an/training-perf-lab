"""Use in-bounds neighboring rows, slicing the gradient back to 512."""
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.127-ppu-train-pack/scripts"))
from stage import Sequence,MODES,init,bench

CASES=("t512","h544","v544","h576","v576")

from stage import Sequence as Base
import torch


class Sequence(Base):
    def prepare_buffers(self,t,h,o):
        self.extra=t-512
        if not self.case.startswith("v"):
            return
        # Source tensors contain exactly 8*512 rows. There is no guard row.
        self.compact=[z[:8,:512].contiguous().view(8*512,-1) for z in (self.a,self.y)]
        self.views={}
        for j,(x,y,args) in enumerate(self.batches[:8]):
            start=min(j*512,8*512-t)
            shift=j*512-start
            u,v=(z.narrow(0,start,t) for z in self.compact)
            assert 0<=start<=start+t<=8*512 and shift in (0,self.extra)
            assert torch.equal(u[shift:shift+512],x[:512])
            assert torch.equal(v[shift:shift+512],y[:512])
            row=self.res[shift:shift+512]
            self.views[x.data_ptr()]=(u,v,(512,h,o,row.data_ptr(),u[shift:].data_ptr(),args[5]))

    def product(self,batch,key,stream=None):
        # Eager runs use a padded reference. The graph uses no hidden guard space.
        x,y,args=batch
        if stream is not None and self.case.startswith("v"):
            batch=self.views[x.data_ptr()]
        else:
            batch=x,y,(512,*args[1:])
        super().product(batch,key,stream)

    def audit_inputs(self):
        if not self.case.startswith("v"):
            return super().audit_inputs()
        for z,ref in zip(self.compact,(self.inputs,self.labels)):
            assert torch.equal(z.cpu(),ref[:8,:512].reshape(8*512,-1))
        # Last batch borrows a prefix. Those rows intentionally have nonzero residuals.
        assert torch.isfinite(self.res).all() and self.res[:self.extra].count_nonzero()>0

import json
import random
from time import perf_counter_ns


def bench(out,seed,cases=CASES,cls=Sequence):
    torch.set_num_threads(2)
    lib=init(out)
    rng=random.Random(seed)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in rng.sample(cases,len(cases)):
            c=cls(lib,seed,case)
            checks=c.validate()
            for i in range(1,6):
                for mode in rng.sample(MODES,len(MODES)):
                    row=dict(seed=seed,case=case,mode=mode,round=i,batch=len(c.batches),us=[],wall=[])
                    if i==1:
                        row.update(checks=checks[mode],probe=c.probe,setup_us=c.setup_us[mode])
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
                        row["wall"].append((perf_counter_ns()-start)/(1000*len(c.batches)))
                        c.addresses()
                        assert c.step.item()==len(c.batches)+c.offset
                        row["us"].append(a.elapsed_time(b)*1000/len(c.batches))
                    c.audit_inputs()
                    row.update(labels_changed=0,inputs_changed=0,tail_nonzero=0,
                               ignored_nonzero=int(c.res[:c.extra].count_nonzero()) if case.startswith("v") else 0)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
            lib.finish_lt()
    lib.close_handle()




if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
