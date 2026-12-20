"""Reduce the AdamW learning rate after step 256 without changing graph structure."""
import ctypes as ct
import json
from pathlib import Path
import random
import sys
from time import perf_counter_ns
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.101-ppu-train-baselines/scripts"))
from baselines import Sequence as Original,init as setup

CASES=("t128","t512","t1024")

MODES=("separate","lt")
STEPS=(8,32,128,256,512,640,672,704,736,768)


def init(out):
    lib=setup(out)
    lib.bind_stream.argtypes=[ct.c_void_p]
    lib.bind_stream.restype=None
    lib.drop_at.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*12
    lib.drop_at.restype=None
    lib.prepare_lt.argtypes=[ct.c_int]*3+[ct.POINTER(ct.c_int)]
    lib.direct.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*4
    lib.finish_lt.restype=None
    return lib


class Sequence(Original):
    def __init__(self,lib,seed,case):
        super().__init__(lib,seed,case)
        t,h,o=int(case[1:]),512,256
        # Regenerate the synthetic data at the requested token count.
        torch.manual_seed(seed+1000)
        pool=(torch.randn(10,1024,h)*2).bfloat16()
        self.inputs=pool[:,:t].contiguous()
        teacher=(torch.randn(o,h)*.03).bfloat16()
        exact=pool.double()@teacher.double().T
        self.labels=exact[:,:t].bfloat16().contiguous()
        self.eval_x=pool[8:].double()
        self.oracle=exact[8:]
        self.eval_y=self.oracle.bfloat16().double()
        self.teacher=teacher.double()
        self.a,self.y=self.inputs.cuda(),self.labels.cuda()
        self.res=self.low.new_empty(t,o)
        self.batches=[(x,y,(t,h,o,self.res.data_ptr(),x.data_ptr(),self.d.data_ptr()))
                      for x,y in zip(self.a[:8],self.y[:8])]*96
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

    def losses(self):
        # Parent constructor also calls losses before the common holdout is ready.
        if not hasattr(self,"eval_x"):
            return super().losses()
        w=self.low.cpu().double()
        train=self.inputs[:8].double()@w.T-self.labels[:8].double()
        test=self.eval_x@w.T-self.eval_y
        return float(train.square().mean()),float(test.square().mean())

    def components(self):
        w=self.low.cpu().double()
        master=self.w.cpu().double()
        error=self.eval_x@w.T-self.oracle
        quant=self.oracle-self.eval_y
        return dict(oracle=float(error.square().mean()),label=float(quant.square().mean()),
                    cross=float(2*(error*quant).mean()),
                    master=float((self.eval_x@master.T-self.oracle).square().mean()),
                    teacher_gap=float(torch.linalg.vector_norm(w-self.teacher)/torch.linalg.vector_norm(self.teacher)))

    def product(self,batch,key,stream=None):
        x,y,args=batch
        if key=="separate":
            self.forward_backward(batch)
            return
        if key=="lt":
            status=self.lib.direct(stream,-1,self.low.data_ptr(),x.data_ptr(),y.data_ptr(),self.res.data_ptr())
            if status!=0:
                raise RuntimeError(status)
        else:
            assert key=="addmm"
            torch.addmm(y,x,self.wt,beta=-1,out=self.res)
        self.lib.gemm(*args)

    def update(self,mode):
        assert mode=="combo"
        self.lib.drop_at(None,*self.plan)

    def chunk(self,mode,stream=None):
        for batch in self.batches[:8]:
            self.product(batch,mode,stream)
            if stream is not None:
                self.lib.drop_at(stream,*self.plan)
            else:
                self.update('combo')

    def run(self,mode):
        for _ in range(len(self.batches)//8):
            self.graphs[mode].replay()

    def inspect(self,mode):
        # Probe both formulas at the active weights. Leave the requested one last.
        self.reset()
        points={}
        self.boundary={}
        norm=torch.linalg.vector_norm
        other=next(k for k in MODES if k!=mode)
        for i,batch in enumerate(self.batches,1):
            if i not in STEPS and i!=257:
                self.product(batch,mode)
                self.update("combo")
                continue
            before=self.w.cpu().double()
            x,y,_=batch
            a=x.cpu().double()
            residual=a@self.low.cpu().double().T-y.cpu().double()
            exact=residual.T@a
            exact_norm=float(norm(exact))
            metrics={}
            for path in (other,mode):
                self.product(batch,path)
                r=self.res.cpu().double()
                d=self.d.cpu().double()
                metrics[path]=dict(res_abs=float(norm(r-residual)),
                                   res_rel=float(norm(r-residual)/norm(residual)),
                                   zero=float((r==0).double().mean()),
                                   dw_abs=float(norm(d-exact)),
                                   dw_rel=float(norm(d-exact))/exact_norm)
            self.update("combo")
            if i in (256,257,512,768):
                lr=.001 if i<=256 else .0001
                m=self.m.cpu().double()/(1-.9**i)
                v=self.v.cpu().double()/(1-.999**i)
                expected=before*(1.-.01*lr)-lr*m/(v.sqrt()+1.e-8)
                error=float((expected-self.w.cpu().double()).abs().max())
                assert error<1.e-7,(i,error)
                self.boundary[i]=error
            if i==257:
                continue
            data=dict(i=i,ref=float(norm(d)),exact=exact_norm,norm=float(self.norm),
                      clipped=float(norm(self.d.cpu().double())),
                      delta=float(norm(self.w.cpu().double()-before)),**metrics)
            points[i]=data,[x.clone() for x in (*self.states,self.d,self.low)]
        return points

    def verify(self,mode):
        refs=self.inspect(mode)
        self.reset()
        checks=[]
        if not hasattr(self,"weights"):
            self.weights={}
        for i in range(8,len(self.batches)+1,8):
            self.graphs[mode].replay()
            if i not in STEPS:
                continue
            self.addresses()
            data,saved=refs[i]
            for x,y in zip((*self.states,self.d,self.low),saved,strict=True):
                assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
                assert torch.isfinite(x).all()
            assert self.step.item()==i and self.v.min()>=0
            assert torch.equal(self.low.view(torch.int16),self.w.bfloat16().view(torch.int16))
            train,test=self.losses()
            self.weights[mode,i]=self.w.cpu().double()
            checks.append(dict(**data,**self.components(),step=int(self.step.item()),checked=self.d.numel(),
                               start=self.start,train=train,test=test,low_self=0,byte_diff=0))
        assert torch.equal(self.y.cpu(),self.labels)
        for row in checks:
            row["update_error_max"]=max(self.boundary.values())
            row["step257_error"]=self.boundary[257]
        return checks

    def validate(self):
        data={k:self.verify(k) for k in MODES}
        norm=torch.linalg.vector_norm
        for i in STEPS:
            w=self.weights["lt",i]
            rel=float(norm(self.weights["separate",i]-w)/norm(w))
            for k in MODES:
                data[k][STEPS.index(i)]["weight_gap"]=rel
        return data


def bench(out,seed):
    torch.set_num_threads(2)
    lib=init(out)
    rng=random.Random(seed)
    with (out/f"run-{seed}.jsonl").open("x") as f:
        for case in rng.sample(CASES,len(CASES)):
            c=Sequence(lib,seed,case)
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
                    assert torch.equal(c.y.cpu(),c.labels)
                    row["labels_changed"]=0
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
            lib.finish_lt()
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
