"""Vary useful rows without extending dW or the eight input-gradient outputs."""
from pathlib import Path
import sys
import random
from time import perf_counter_ns
import ctypes as ct
import json
import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.125-ppu-train-pad/scripts"))
from condition import Sequence as Parent,Original,init,STEPS

CASES=("t480_480","h480_513","v480_513","t496_496","h496_513","v496_513","t504_504","h504_513","v504_513","t512_512","h512_513","v512_513")
MODES=("lt",)


class Sequence(Parent):
    def __init__(self,lib,seed,case):
        Original.__init__(self,lib,seed,case)
        self.valid,t=map(int,case[1:].split("_"))
        h,o=512,256
        self.case=case
        assert 0<self.valid<=t<=min(8*self.valid,1024)
        torch.manual_seed(seed+1000)
        pool=(torch.randn(10,1024,h)*2).bfloat16()
        teacher=(torch.randn(o,h)*.03).bfloat16()
        exact=pool.double()@teacher.double().T
        self.inputs=pool[:,:t].clone().contiguous()
        self.labels=exact[:,:t].bfloat16().contiguous()
        self.inputs[:,self.valid:]=0.
        self.labels[:,self.valid:]=0.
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
        self.extra=t-self.valid
        self.dx=self.low.new_empty(8,self.valid,h)
        self.slot={x.data_ptr():j for j,(x,_,_) in enumerate(self.batches[:8])}
        self.errors=[]
        self.dx_refs={}
        self.shifts={}
        if not self.case.startswith("v"):
            return
        # Source tensors contain exactly 8*self.valid rows. There is no guard row.
        self.compact=[z[:8,:self.valid].contiguous().view(8*self.valid,-1) for z in (self.a,self.y)]
        self.views={}
        for j,(x,y,args) in enumerate(self.batches[:8]):
            start=min(j*self.valid,8*self.valid-t)
            shift=j*self.valid-start
            u,v=(z.narrow(0,start,t) for z in self.compact)
            assert 0<=start<=start+t<=8*self.valid and 0<=shift<=self.extra
            self.shifts[x.data_ptr()]=shift
            assert torch.equal(u[shift:shift+self.valid],x[:self.valid])
            assert torch.equal(v[shift:shift+self.valid],y[:self.valid])
            row=self.res[shift:shift+self.valid]
            self.views[x.data_ptr()]=(u,v,(self.valid,h,o,row.data_ptr(),u[shift:].data_ptr(),args[5]))

    def product(self,batch,key,stream=None):
        # Eager runs use a padded reference. The graph uses no hidden guard space.
        x,y,args=batch
        if stream is not None and self.case.startswith("v"):
            batch=self.views[x.data_ptr()]
        else:
            batch=x,y,(self.valid,*args[1:])
        super().product(batch,key,stream)

        shift=self.shifts[x.data_ptr()] if stream is not None and self.case.startswith("v") else 0
        g=self.res[shift:shift+self.valid]
        j=self.slot[x.data_ptr()]
        torch.mm(g,self.low,out=self.dx[j])
        if stream is None and key=="lt":
            i=int(self.step.item())+1
            assert j==(i-1)%8
            if i+7-j in STEPS:
                if j==0:
                    self.errors=[]
                ref=g.cpu().double()@self.low.cpu().double()
                err=float(torch.linalg.vector_norm(self.dx[j].cpu().double()-ref)/torch.linalg.vector_norm(ref))
                assert err<.01
                self.errors.append(err)
                if j==7:
                    assert len(self.errors)==8
                    self.dx_refs[i]=(self.dx.clone(),max(self.errors))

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
            dx,err=self.dx_refs[i]
            assert torch.equal(self.dx.view(torch.int16),dx.view(torch.int16))
            data.update(dx_rel=err,dx_checked=self.dx.numel(),dx_diff=0)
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
        return checks

    def audit_inputs(self):
        assert torch.equal(self.a.cpu(),self.inputs) and torch.equal(self.y.cpu(),self.labels)
        if not self.case.startswith("v"):
            assert not self.res[self.valid:].count_nonzero()
            return
        for z,ref in zip(self.compact,(self.inputs,self.labels)):
            assert torch.equal(z.cpu(),ref[:8,:self.valid].reshape(8*self.valid,-1))
        # Last batch borrows a prefix. Those rows intentionally have nonzero residuals.
        assert torch.isfinite(self.res).all() and self.res[:self.extra].count_nonzero()>0

    def losses(self):
        # Parent constructor also calls losses before the common holdout is ready.
        if not hasattr(self,"eval_x"):
            return super().losses()
        w=self.low.cpu().double()
        train=self.inputs[:8,:self.valid].double()@w.T-self.labels[:8,:self.valid].double()
        test=self.eval_x@w.T-self.eval_y
        return float(train.square().mean()),float(test.square().mean())

    def inspect(self,mode):
        # Probe both formulas at the active weights. Leave the requested one last.
        self.reset()
        points={}
        norm=torch.linalg.vector_norm
        assert mode=="lt"
        other="separate"
        for i,batch in enumerate(self.batches,1):
            if i not in STEPS:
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
                assert not r[self.valid:].count_nonzero()
                metrics[path]=dict(res_abs=float(norm(r-residual)),
                                   res_rel=float(norm(r-residual)/norm(residual)),
                                   zero=float((r[:self.valid]==0).double().mean()),
                                   dw_abs=float(norm(d-exact)),
                                   dw_rel=float(norm(d-exact))/exact_norm)
            self.update("combo")
            data=dict(i=i,ref=float(norm(d)),exact=exact_norm,norm=float(self.norm),
                      clipped=float(norm(self.d.cpu().double())),
                      delta=float(norm(self.w.cpu().double()-before)),**metrics)
            points[i]=data,[x.clone() for x in (*self.states,self.d,self.low)]
        return points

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
                    row.update(labels_changed=0,inputs_changed=0,tail_nonzero=0,
                               ignored_nonzero=int(c.res[:c.extra].count_nonzero()) if case.startswith("v") else 0)
                    print(json.dumps(row,allow_nan=False),file=f,flush=True)
            print(seed,case,flush=True)
            del c
            lib.finish_lt()
    lib.close_handle()


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]))
