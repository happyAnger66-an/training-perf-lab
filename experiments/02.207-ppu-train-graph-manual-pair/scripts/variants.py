"""Train one linear layer on a fixed cycle of eight different row counts."""
import ctypes as ct
import random
import weakref
from pathlib import Path
import sys
from time import perf_counter_ns

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence as View,Original,Parent,MODES,STEPS,bench,init

TIMES=(515,519,527,535,543,551,555,575)
CASES=("t540_0","t540_1")
STRATEGIES=[[2,1],[2,1]]


def routing(t,policy):
    policy=STRATEGIES[policy][0]
    # 0 full, 1 all single-row, 2 all double-row, 3/4 selective.
    if policy==0 or (policy==3 and t>551) or (policy==4 and t>555):
        return 0,0
    return t-511,(1 if policy==1 else 2)

WINDOWS=(8,16,32,64,128,256,512)
REPEATS=7


class Group:
    def __init__(self):
        self.graphs=[]
        self.index=0

    def replay(self):
        self.graphs[self.index].replay()
        self.index=(self.index+1)%len(self.graphs)


class OriginalCycle(View):
    def __init__(self,lib,seed,case):
        Original.__init__(self,lib,seed,case)
        self.policy=int(case.split("_")[1])
        assert int(case[1:].split("_")[0])*8==sum(TIMES)
        lib.select_lt.argtypes=[ct.c_int]
        lib.select_lt.restype=None
        lib.attributes.argtypes=[ct.c_int,ct.POINTER(ct.c_int)]
        lib.attributes.restype=None
        lib.norm_last.argtypes=[ct.c_int]+[ct.c_void_p]*3+[ct.c_int]+[ct.c_void_p]*12
        lib.norm_last.restype=None
        h,o=512,256
        torch.manual_seed(seed+1000)
        pool=(torch.randn(10,1024,h)*2).bfloat16()
        teacher=(torch.randn(o,h)*.03).bfloat16()
        exact=pool.double()@teacher.double().T
        self.inputs=torch.cat([pool[j,:t] for j,t in enumerate(TIMES)])
        self.labels=torch.cat([exact[j,:t] for j,t in enumerate(TIMES)]).bfloat16()
        self.eval_x=pool[8:].double()
        self.oracle=exact[8:]
        self.eval_y=self.oracle.bfloat16().double()
        self.teacher=teacher.double()
        self.a,self.y=self.inputs.cuda(),self.labels.cuda()
        self.dx=self.low.new_empty(sum(TIMES),h)
        self.slots=self.dx.split(TIMES)
        self.residuals=self.low.new_empty(sum(TIMES),o).split(TIMES)
        self.slot={}
        self.dx_refs={}
        self.probe=dict(slots=[])
        self.batches=[]
        self.reset()
        for j,(x,y,g) in enumerate(zip(self.a.split(TIMES),self.y.split(TIMES),self.residuals)):
            t=x.size(0)
            self.slot[x.data_ptr()]=j
            self.batches.append((x,y,(t,h,o,g.data_ptr(),x.data_ptr(),self.d.data_ptr())))
            lib.select_lt(j)
            found=ct.c_int()
            rc=lib.prepare_lt(t,h,o,ct.byref(found))
            r,kind=routing(t,self.policy)
            values=(ct.c_int*4)()
            lib.attributes(100*r+kind,values)
            probe=dict(query=rc,found=found.value,status=[],t=t,k=t-r,rows=r,kind=kind,
                       regs=values[0],local_bytes=values[1],shared_bytes=values[2],
                       max_threads=values[3])
            self.probe["slots"].append(probe)
            assert rc==0 and 0<found.value<=4
            for rank in range(found.value):
                g.fill_(float("nan"))
                status=lib.direct(None,rank,self.low.data_ptr(),x.data_ptr(),y.data_ptr(),g.data_ptr())
                probe["status"].append(status)
                if status==0:
                    assert torch.isfinite(g).all()
                    break
            else:
                raise RuntimeError(probe)
        self.batches*=96
        self.start=self.losses()[1]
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
            copies=STRATEGIES[self.policy][1]
            assert 96%copies==0
            torch.cuda.reset_peak_memory_stats()
            self.probe["allocated_before"]=torch.cuda.memory_allocated()
            self.probe["reserved_before"]=torch.cuda.memory_reserved()
            self.probe["copies"]=copies
            width=8
            assert width in (1,2,4,8)
            self.probe["width"]=width
            group=Group()
            for _ in range(copies):
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    self.chunk(key,stream.cuda_stream,0,width)
                group.graphs.append(graph)
            self.graphs[key]=group
            lib.bind_stream(None)
            self.reset()
            torch.cuda.synchronize()
            for _ in range(copies):
                group.replay()
            torch.cuda.synchronize()
            self.probe["allocated_after"]=torch.cuda.memory_allocated()
            self.probe["reserved_after"]=torch.cuda.memory_reserved()
            self.probe["peak"]=torch.cuda.max_memory_allocated()
            self.setup_us[key]=(perf_counter_ns()-t)/1000
            assert self.step.item()==8*copies
        self.reset()


    def losses(self):
        if not hasattr(self,"eval_x"):
            return super().losses()
        w=self.low.cpu().double()
        train=self.inputs.double()@w.T-self.labels.double()
        test=self.eval_x@w.T-self.eval_y
        return float(train.square().mean()),float(test.square().mean())

    def audit_inputs(self):
        assert torch.equal(self.a.cpu(),self.inputs) and torch.equal(self.y.cpu(),self.labels)
        assert all(torch.isfinite(g).all() for g in self.residuals)

    def product(self,batch,key,stream=None):
        x,y,params=batch
        j=self.slot[x.data_ptr()]
        self.lib.select_lt(j)
        self.valid=TIMES[j]
        self.res=self.residuals[j]
        self.rows,kind=routing(self.valid,self.policy)
        self.code=100*self.rows+kind
        k=self.valid-self.rows
        Parent.product(self,(x,y,(k,*params[1:])),key,stream)
        g=self.res
        if self.rows:
            gx=g[k:]
            xx=x[k:]
            if stream is None:
                # Eager FP32 rank-one additions are outside timing and independent
                # of the compiled fused kernel. Add before clipping, in row order.
                gf,xf=gx.float(),xx.float()
                for r in range(self.rows):
                    self.d.add_(gf[r].unsqueeze(1)*xf[r].unsqueeze(0))
            else:
                self.tail=gx.data_ptr(),xx.data_ptr()
        j=self.slot[x.data_ptr()]
        torch.mm(g,self.low,out=self.slots[j])
        if stream is None and key=="lt":
            i=int(self.step.item())+1
            assert j==(i-1)%8
            if i+7-j in STEPS:
                if j==0:
                    self.errors=[]
                ref=g.cpu().double()@self.low.cpu().double()
                err=float(torch.linalg.vector_norm(self.slots[j].cpu().double()-ref)/torch.linalg.vector_norm(ref))
                assert err<.01
                self.errors.append(err)
                if j==7:
                    assert len(self.errors)==8
                    self.dx_refs[i]=(self.dx.clone(),max(self.errors))

    def chunk(self,mode,stream=None,start=0,width=8):
        for batch in self.batches[start:start+width]:
            self.product(batch,mode,stream)
            if stream is None:
                self.update("combo")
            elif self.rows:
                self.lib.norm_last(self.code,stream,*self.tail,*self.plan)
            else:
                self.lib.on_stream(stream,*self.plan)


class Direct:
    """Submit the identical kernels from Python on the already bound stream."""
    def __init__(self,seq):
        self.seq=weakref.proxy(seq)
        self.stream=torch.cuda.current_stream().cuda_stream

    def replay(self):
        self.seq.chunk("lt",self.stream)


class Sequence(OriginalCycle):
    def __init__(self,lib,seed,case):
        super().__init__(lib,seed,case)
        self.measure_short=case==CASES[0]
        self.seed=seed
        self.reusable=self.graphs["lt"]
        if self.measure_short:
            self.graphs["lt"]=Direct(self)

    def validate(self):
        checks=super().validate()
        if self.measure_short:
            self.probe["short"]=self.windows()
        return checks

    def windows(self):
        stream=torch.cuda.Stream()
        self.lib.bind_stream(stream.cuda_stream)
        rng=random.Random(self.seed+8000)
        rows=[]
        methods=("direct","fresh","manual","reuse")

        def run(method,steps):
            self.reset()
            torch.cuda.synchronize()
            with torch.cuda.stream(stream):
                start=perf_counter_ns()
                if method=="fresh":
                    g=torch.cuda.CUDAGraph()
                    with torch.cuda.graph(g,stream=stream):
                        self.chunk("lt",stream.cuda_stream)
                elif method=="manual":
                    g=torch.cuda.CUDAGraph()
                    g.capture_begin()
                    self.chunk("lt",stream.cuda_stream)
                    g.capture_end()
                elif method=="reuse":
                    g=self.reusable
                else:
                    g=None
                ready=perf_counter_ns()
                for _ in range(steps//8):
                    if g is None:
                        self.chunk("lt",stream.cuda_stream)
                    else:
                        g.replay()
                issued=perf_counter_ns()
                stream.synchronize()
                end=perf_counter_ns()
            assert self.step.item()==steps
            return dict(wall_ns=end-start,prepare_ns=ready-start,
                        submit_ns=issued-ready,drain_ns=end-issued)

        def state():
            return (*self.states,self.low,self.d,self.dx)

        try:
            for method in methods:
                run(method,8)
            for steps in rng.sample(WINDOWS,len(WINDOWS)):
                # Build an untimed direct reference for this horizon.
                run("direct",steps)
                ref=[x.clone() for x in state()]
                for repeat in range(1,REPEATS+1):
                    for order,method in enumerate(rng.sample(methods,len(methods))):
                        timing=run(method,steps)
                        for x,y in zip(state(),ref,strict=True):
                            assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
                        rows.append(dict(method=method,steps=steps,repeat=repeat,order=order,
                                         checked=sum(x.numel()*x.element_size() for x in state()),
                                         byte_diff=0,**timing))
        finally:
            self.lib.bind_stream(None)
        self.audit_inputs()
        return rows


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
