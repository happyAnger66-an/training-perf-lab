"""Compare identical eight-step eager and captured feedback loops."""
import ctypes as ct
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.101-ppu-train-baselines/scripts"))
from baselines import Sequence as Original,init as setup,CASES

MODES=("tensor","tensor_graph","combo","combo_graph")
STEPS=(8,32,128,248,256)


def init(out):
    lib=setup(out)
    lib.bind_stream.argtypes=[ct.c_void_p]
    lib.bind_stream.restype=None
    lib.on_stream.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*12
    lib.on_stream.restype=None
    return lib


class Sequence(Original):
    def __init__(self,lib,seed,case):
        super().__init__(lib,seed,case)
        self.graphs={}
        self.setup_us={}
        stream=torch.cuda.Stream()
        for key in ("tensor","combo"):
            self.reset()
            torch.cuda.synchronize()
            lib.bind_stream(stream.cuda_stream)
            with torch.cuda.stream(stream):
                for _ in range(3):
                    self.chunk(key,stream.cuda_stream)
            torch.cuda.synchronize()
            t=perf_counter_ns()
            graph=torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph,stream=stream):
                self.chunk(key,stream.cuda_stream)
            self.graphs[key+"_graph"]=graph
            lib.bind_stream(None)
            self.reset()
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            self.setup_us[key+"_graph"]=(perf_counter_ns()-t)/1000
            assert self.step.item()==8
        self.reset()

    def chunk(self,mode,stream=None):
        for batch in self.batches[:8]:
            self.forward_backward(batch)
            if mode=="combo" and stream is not None:
                self.lib.on_stream(stream,*self.plan)
            else:
                self.update(mode)

    def run(self,mode):
        if mode in self.graphs:
            for _ in range(32):
                self.graphs[mode].replay()
        else:
            for _ in range(32):
                self.chunk(mode)

    def verify(self,mode):
        key=mode.removesuffix("_graph")
        self.reset()
        refs={}
        for i,batch in enumerate(self.batches,1):
            self.forward_backward(batch)
            if i in STEPS:
                norm=float(torch.linalg.vector_norm(self.d.cpu().double()))
            self.update(key)
            if i in STEPS:
                total=float(self.total if key=="tensor" else self.norm)
                refs[i]=norm,total,[x.clone() for x in (*self.states,self.d,self.low)]
        self.reset()
        checks=[]
        for i in range(8,257,8):
            if mode in self.graphs:
                self.graphs[mode].replay()
            else:
                self.chunk(mode)
            if i not in STEPS:
                continue
            self.addresses()
            norm,total,saved=refs[i]
            for x,y in zip((*self.states,self.d,self.low),saved,strict=True):
                assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
                assert torch.isfinite(x).all()
            assert self.step.item()==i and self.v.min()>=0
            assert torch.equal(self.low.view(torch.int16),self.w.bfloat16().view(torch.int16))
            train,test=self.losses()
            checks.append(dict(i=i,step=int(self.step.item()),checked=self.d.numel(),
                               start=self.start,train=train,test=test,low_self=0,byte_diff=0,
                               ref=norm,norm=total,clipped=float(torch.linalg.vector_norm(self.d.cpu().double()))))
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
                        row["setup_us"]=c.setup_us.get(mode,0.)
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
