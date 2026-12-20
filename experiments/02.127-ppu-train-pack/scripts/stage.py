"""Stage compact batches in a reusable zero-tailed buffer or pad ahead of time."""
from pathlib import Path
import sys
import random
from time import perf_counter_ns
import ctypes as ct
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.125-ppu-train-pad/scripts"))
from condition import Sequence as Parent,Original,init

CASES=("t512","p1024","d1024")
MODES=("lt",)


class Sequence(Parent):
    def __init__(self,lib,seed,case):
        Original.__init__(self,lib,seed,case)
        t,h,o=int(case[1:]),512,256
        self.case=case
        assert 512<=t<=1024
        torch.manual_seed(seed+1000)
        pool=(torch.randn(10,1024,h)*2).bfloat16()
        teacher=(torch.randn(o,h)*.03).bfloat16()
        exact=pool.double()@teacher.double().T
        self.inputs=pool[:,:t].clone().contiguous()
        self.labels=exact[:,:t].bfloat16().contiguous()
        self.inputs[:,512:]=0.
        self.labels[:,512:]=0.
        self.eval_x=pool[8:].double()
        self.oracle=exact[8:]
        self.eval_y=self.oracle.bfloat16().double()
        self.teacher=teacher.double()
        self.a,self.y=self.inputs.cuda(),self.labels.cuda()
        self.res=self.low.new_empty(t,o)
        self.batches=[(x,y,(t,h,o,self.res.data_ptr(),x.data_ptr(),self.d.data_ptr()))
                      for x,y in zip(self.a[:8],self.y[:8])]*96
        self.prepare_buffers(t,h,o)
        self.start=self.losses()[1]
        found=ct.c_int()
        self.reset()
        rc=lib.prepare_lt(*self.batches[0][2][:3],ct.byref(found))
        self.probe=dict(query=rc,found=found.value,status=[])
        assert rc==0 and 0<found.value<=4,self.probe
        x,y,_=self.batches[0]
        for rank in range(found.value):
            self.res.fill_(float("nan"))
            status=lib.direct(None,rank,self.low.data_ptr(),x.data_ptr(),y.data_ptr(),self.res.data_ptr())
            self.probe["status"].append(status)
            if status==0:
                assert torch.isfinite(self.res).all()
                break
        else:
            raise RuntimeError(self.probe)
        self.graphs={}
        self.setup_us={}
        stream=torch.cuda.Stream()
        for key in MODES:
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
            self.graphs[key]=graph
            lib.bind_stream(None)
            self.reset()
            torch.cuda.synchronize()
            graph.replay()
            torch.cuda.synchronize()
            self.setup_us[key]=(perf_counter_ns()-t)/1000
            assert self.step.item()==8
        self.reset()

    def prepare_buffers(self,t,h,o):
        if self.case.startswith("d"):
            self.compact=self.a[:8,:512].contiguous(),self.y[:8,:512].contiguous()
            self.xbuf,self.ybuf=self.a.new_zeros(t,h),self.y.new_zeros(t,o)
            self.sources={x.data_ptr():(a,b) for (x,_,_),a,b in
                          zip(self.batches[:8],*self.compact,strict=True)}

    def stage(self,x,y):
        a,b=self.sources[x.data_ptr()]
        self.xbuf[:512].copy_(a)
        self.ybuf[:512].copy_(b)

    def product(self,batch,key,stream=None):
        # Eager correctness uses pre-padded tensors. Only the captured path stages.
        if stream is not None and self.case.startswith("d"):
            x,y,args=batch
            self.stage(x,y)
            batch=self.xbuf,self.ybuf,(*args[:4],self.xbuf.data_ptr(),args[5])
        super().product(batch,key,stream)

    def audit_inputs(self):
        assert torch.equal(self.a.cpu(),self.inputs) and torch.equal(self.y.cpu(),self.labels)
        if self.case.startswith("d"):
            for source,ref,buf in zip(self.compact,(self.inputs,self.labels),(self.xbuf,self.ybuf)):
                assert torch.equal(source.cpu(),ref[:8,:512])
                assert torch.equal(buf.cpu(),ref[7])
                assert not buf[512:].count_nonzero()
        assert not self.res[512:].count_nonzero()

    def validate(self):
        data={k:self.verify(k) for k in MODES}
        self.audit_inputs()
        return data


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
                    row.update(labels_changed=0,inputs_changed=0,tail_nonzero=0)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
            lib.finish_lt()
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
