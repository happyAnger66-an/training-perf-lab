"""Train two linear layers on a fixed cycle of eight different row counts."""
import ctypes as ct
import random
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


LIMITS=(1024,1024)
JOINT=[1,1]
CUTOFF=[256,64]
SEED_OFFSET=2800
WIDTHS=[-1,-1]
ACT=[1,1]
SHARE=[2,2]
WINDOWS=[64,72,80,88,96,104,112,120,128,136,144,152,160,192,256,384,512,768]
GRIDS=[[64,80,96,112,128,144,160,192,256,384,512,768],[80,96,112,128,144,160,192,256,384,512,768],[96,112,128,144,160,192,256,384,512,768]]
RULES=["first","twice","margin"]
MARGIN=.228


def accepted(rule,values):
    if rule=="twice":
        return len(values)>=2 and max(values[-2:])<=.23
    if rule=="margin":
        return values[-1]<=MARGIN
    assert rule=="first"
    return values[-1]<=.23



class Group:
    def __init__(self):
        self.graphs=[]
        self.index=0

    def replay(self):
        self.graphs[self.index].replay()
        self.index=(self.index+1)%len(self.graphs)


class Sequence(View):
    def __init__(self,lib,seed,case):
        seed+=SEED_OFFSET
        self.lib=lib
        self.offset=0
        torch.manual_seed(seed)
        self.w=(torch.randn(768,512)*.02).cuda()
        self.m=torch.zeros_like(self.w)
        self.v=torch.zeros_like(self.w)
        self.step=self.w.new_zeros(())
        self.states=self.w,self.m,self.v,self.step
        self.initial=[x.clone() for x in self.states]
        self.d=torch.empty_like(self.w)
        self.low=self.w.bfloat16()
        self.w1,self.w2=self.low.split([512,256])
        self.d1,self.d2=self.d.split([512,256])
        self.scratch=torch.empty_like(self.low)
        self.norm,self.scale,self.coeff=(self.d.new_empty(s) for s in ((),(),(2,)))
        self.tmp=self.d.new_empty(4096,dtype=torch.float64)
        self.args=(self.w.numel(),*(x.data_ptr() for x in (self.d,self.scratch,self.tmp,self.norm,
                   self.scale,*self.states,self.coeff,self.low)))
        self.ptrs=[x.data_ptr() for x in (*self.states,self.d)]
        self.table=self.d.new_empty(1024,2)
        lib.populate.argtypes=[ct.c_int,ct.c_void_p]
        lib.populate.restype=None
        lib.populate(1024,self.table.data_ptr())
        self.plan=(*self.args,self.table.data_ptr())
        lib.update_two.argtypes=[ct.c_int]+lib.on_stream.argtypes
        lib.update_two.restype=None
        lib.mask_launch.argtypes=[ct.c_int,ct.c_void_p,ct.c_int,ct.c_void_p,ct.c_void_p]
        lib.mask_launch.restype=None
        lib.setup_hidden.argtypes=[ct.c_int,ct.POINTER(ct.c_int)]
        lib.activation.argtypes=[ct.c_void_p,ct.c_int]+[ct.c_void_p]*3
        self.use=[]
        lib.begin_layout.argtypes=[ct.c_int]
        lib.begin_layout.restype=None
        lib.make_plan.argtypes=[ct.c_int,ct.c_int,ct.POINTER(ct.c_int)]
        lib.run_plan.argtypes=[ct.c_int,ct.c_void_p,ct.c_int]+[ct.c_void_p]*4
        lib.schedule_two.argtypes=[ct.c_int]*3+[ct.c_void_p]*5+lib.on_stream.argtypes[1:]
        lib.schedule_two.restype=None
        lib.joint_attrs.argtypes=[ct.c_int,ct.c_int,ct.POINTER(ct.c_int)]
        lib.joint_attrs.restype=None
        self.joint=JOINT[int(case.split("_")[1])]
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
        # Two-layer teacher is evaluated before the final label rounding.
        first=(torch.randn(h,h)*.04).bfloat16().double()
        self.teacher_first=first
        self.seed=seed
        exact=torch.relu(pool.double()@first.T)@teacher.double().T
        self.inputs=torch.cat([pool[j,:t] for j,t in enumerate(TIMES)])
        self.labels=torch.cat([exact[j,:t] for j,t in enumerate(TIMES)]).bfloat16()
        self.eval_x=pool[8:].double()
        self.oracle=exact[8:]
        self.eval_y=self.oracle.bfloat16().double()
        self.teacher=teacher.double()
        self.a,self.y=self.inputs.cuda(),self.labels.cuda()
        self.dx=self.low.new_empty(sum(TIMES),h)
        self.hidden=self.low.new_empty(sum(TIMES),h).split(TIMES)
        self.slots=self.dx.split(TIMES)
        self.residuals=self.low.new_empty(sum(TIMES),o).split(TIMES)
        self.slot={}
        self.dx_refs={}
        self.probe=dict(slots=[])
        self.batches=[]
        self.reset()
        lib.begin_layout(SHARE[self.policy])
        for j,(x,y,g) in enumerate(zip(self.a.split(TIMES),self.y.split(TIMES),self.residuals)):
            t=x.size(0)
            self.slot[x.data_ptr()]=j
            self.batches.append((x,y,(t,h,o,g.data_ptr(),x.data_ptr(),self.d.data_ptr())))
            lib.select_lt(j)
            found=ct.c_int()
            rc=lib.make_plan(0,t,ct.byref(found))
            r,kind=routing(t,self.policy)
            values=(ct.c_int*4)()
            if r:
                lib.joint_attrs(r,self.joint,values)
            else:
                lib.attributes(0,values)
            probe=dict(query=rc,found=found.value,status=[],t=t,k=t-r,rows=r,kind=kind,
                       regs=values[0],local_bytes=values[1],shared_bytes=values[2],
                       max_threads=values[3])
            self.probe["slots"].append(probe)
            assert rc==0 and 0<found.value<=4
            for rank in range(found.value):
                g.fill_(float("nan"))
                status=lib.run_plan(0,None,rank,self.w2.data_ptr(),x.data_ptr(),y.data_ptr(),g.data_ptr())
                probe["status"].append(status)
                if status==0:
                    assert torch.isfinite(g).all()
                    break
            else:
                raise RuntimeError(probe)
            count=ct.c_int()
            setup=lib.make_plan(1,t,ct.byref(count))
            z=self.hidden[j]
            target=torch.relu(x@self.w1.T)
            attempts=[]
            choice=-1
            if setup==0:
                for rank in range(count.value):
                    z.zero_()
                    rc=lib.run_plan(1,None,rank,self.w1.data_ptr(),x.data_ptr(),None,z.data_ptr())
                    delta=int((target.view(torch.int16)!=z.view(torch.int16)).count_nonzero()) if rc==0 else -1
                    attempts.append([rc,delta])
                    if rc==0 and delta==0:
                        choice=rank
                        break
            use=bool(ACT[self.policy] and choice>=0)
            self.use.append(use)
            probe.update(hidden_query=setup,hidden_count=count.value,attempts=attempts,choice=choice,use=use)
        assert all(self.use)
        lib.read_layout.argtypes=[ct.POINTER(ct.c_ulonglong)]
        lib.read_layout.restype=None
        buf=(ct.c_ulonglong*20)()
        lib.read_layout(buf)
        self.probe["scratch"]=dict(required=list(buf[:16]),before=buf[16],after=buf[17],
                                   budget=buf[18],buffers=buf[19])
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
        train=torch.relu(self.inputs.double()@w[:512].T)@w[512:].T-self.labels.double()
        test=torch.relu(self.eval_x@w[:512].T)@w[512:].T-self.eval_y
        return float(train.square().mean()),float(test.square().mean())

    def validate(self):
        verified=super().validate()
        # Independent of the holdout used to select the stopping horizon.
        generator=torch.Generator().manual_seed(self.seed+9000)
        test_x=(torch.randn(2,1024,512,generator=generator)*2).bfloat16().double()
        test_y=(torch.relu(test_x@self.teacher_first.T)@self.teacher.T).bfloat16().double()
        self.probe["windows"]=self.measure_horizons(test_x,test_y)
        return verified

    def measure_horizons(self,test_x,test_y):
        def error(x,y):
            a,b=self.low.cpu().double().split([512,256])
            h=torch.relu(x@a.T).bfloat16().double()
            prediction=(h@b.T).bfloat16().double()
            return float((prediction-y).square().mean())

        def state():
            return (*self.states,self.low,self.d,self.dx)

        ref={}
        self.reset()
        for i,batch in enumerate(self.batches,1):
            self.product(batch,"lt")
            self.update("combo")
            if i in WINDOWS:
                ref[i]=[x.clone() for x in state()],error(self.eval_x,self.eval_y),error(test_x,test_y)
        rows=[]
        clock=random.Random(self.seed+32000)
        for repeat in range(1,6):
            for steps in clock.sample(WINDOWS,len(WINDOWS)):
                self.reset()
                begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                torch.cuda.synchronize()
                start=perf_counter_ns()
                begin.record()
                for _ in range(steps//8):
                    self.graphs["lt"].replay()
                end.record()
                end.synchronize()
                wall_ns=perf_counter_ns()-start
                elapsed_us=begin.elapsed_time(end)*1000
                saved,valid,test=ref[steps]
                assert self.step.item()==steps
                for a,b in zip(state(),saved,strict=True):
                    assert torch.equal(a.reshape(-1).view(torch.uint8),b.reshape(-1).view(torch.uint8))
                rows.append(dict(steps=steps,repeat=repeat,elapsed_us=elapsed_us,wall_ns=wall_ns,
                                 valid=valid,test=test,byte_diff=0))
        # This timer includes validation and synchronous decisions, but not setup or test scoring.
        x=self.eval_x.reshape(-1,512).bfloat16().cuda()
        y=self.eval_y.reshape(-1,256).float().cuda()
        def evaluate():
            h=torch.mm(x,self.w1.T).relu_()
            return torch.mm(h,self.w2.T).float().sub_(y).square_().mean()

        self.reset()
        stream=torch.cuda.Stream()
        stream.wait_stream(torch.cuda.current_stream())
        with torch.cuda.stream(stream):
            for _ in range(3):
                evaluate()
        stream.synchronize()
        captured=torch.cuda.CUDAGraph()
        with torch.cuda.graph(captured,stream=stream):
            result=evaluate()
        captured.replay()
        torch.cuda.synchronize()
        assert evaluate().item()==result.item()
        online=[]
        configs=[(mode,idx) for idx in range(len(GRIDS)) for mode in RULES]
        for repeat in range(1,6):
            for mode,idx in clock.sample(configs,len(configs)):
                self.reset()
                begin,end=(torch.cuda.Event(enable_timing=True) for _ in range(2))
                begin.record()
                end.record()
                torch.cuda.synchronize()
                seen=[]
                prev=0
                start=perf_counter_ns()
                begin.record()
                for step in GRIDS[idx]:
                    for _ in range((step-prev)//8):
                        self.graphs["lt"].replay()
                    captured.replay()
                    value=float(result.item())
                    seen.append([step,value])
                    prev=step
                    if accepted(mode,[v for _,v in seen]):
                        break
                end.record()
                end.synchronize()
                wall=perf_counter_ns()-start
                elapsed=begin.elapsed_time(end)*1000
                assert self.step.item()==prev
                saved,valid,test=ref[prev]
                for a,b in zip(state(),saved,strict=True):
                    assert torch.equal(a.reshape(-1).view(torch.uint8),b.reshape(-1).view(torch.uint8))
                online.append(dict(mode=mode,grid=idx,repeat=repeat,seen=seen,steps=prev,
                                   valid=valid,test=test,byte_diff=0,elapsed_us=elapsed,wall_ns=wall))
        self.probe["online"]=online
        return rows

    def audit_inputs(self):
        assert torch.equal(self.a.cpu(),self.inputs) and torch.equal(self.y.cpu(),self.labels)
        assert all(torch.isfinite(g).all() for g in self.residuals)

    def update(self,mode):
        # Eager reference has already applied any tail rows by independent outer products.
        self.lib.schedule_two(CUTOFF[self.policy],0,0,None,None,None,None,None,*self.plan)

    def addresses(self):
        assert [t.data_ptr() for t in (*self.states,self.d)]==self.ptrs

    def components(self):
        w=self.low.cpu().double()
        master=self.w.cpu().double()
        hidden=torch.relu(self.eval_x@w[:512].T)
        delivery=(hidden.bfloat16().double()@w[512:].T).bfloat16().double()
        error=hidden@w[512:].T-self.oracle
        quant=self.oracle-self.eval_y
        master_error=torch.relu(self.eval_x@master[:512].T)@master[512:].T-self.oracle
        return dict(delivery=float((delivery-self.eval_y).square().mean()),
                    oracle=float(error.square().mean()),label=float(quant.square().mean()),
                    cross=float(2*(error*quant).mean()),master=float(master_error.square().mean()),
                    teacher_gap=float(torch.linalg.vector_norm(error)/torch.linalg.vector_norm(self.oracle)))

    def inspect(self,mode):
        self.reset()
        points={}
        norm=torch.linalg.vector_norm
        for i,batch in enumerate(self.batches,1):
            self.product(batch,mode)
            j=(i-1)%8
            if i+7-j in STEPS:
                if j==0:
                    errors=[]
                    blocked=0
                g=self.residuals[j].cpu().double()
                dz=self.slots[j].cpu().double()
                expected=g@self.w2.cpu().double()
                mask=self.hidden[j].cpu()<=0
                assert not dz[mask].count_nonzero()
                blocked+=int(mask.sum())
                expected.masked_fill_(mask,0.)
                errors.append(float(norm(dz-expected)/norm(expected)))
                if j==7:
                    assert max(errors)<.01 and len(errors)==8
                    self.dx_refs[i]=(self.dx.clone(),max(errors))
            if i not in STEPS:
                self.update("combo")
                continue
            before=self.w.cpu().double()
            x,y=(a.cpu().double() for a in batch[:2])
            z=self.hidden[j].cpu().double()
            true_z=torch.relu(x@self.w1.cpu().double().T)
            true_g=z@self.w2.cpu().double().T-y
            a,b=dz.T@x,g.T@z
            exact=torch.cat([a,b])
            d=self.d.cpu().double()
            metrics=dict(res_abs=float(norm(g-true_g)),res_rel=float(norm(g-true_g)/norm(true_g)),
                         zero=float((g==0).double().mean()),z_rel=float(norm(z-true_z)/norm(true_z)),
                         dw_abs=float(norm(d-exact)),dw_rel=float(norm(d-exact)/norm(exact)),
                         d1_rel=float(norm(d[:512]-a)/norm(a)),d2_rel=float(norm(d[512:]-b)/norm(b)))
            assert max(metrics[k] for k in ("res_rel","z_rel","d1_rel","d2_rel"))<.01
            self.update("combo")
            clipped=self.d.cpu().double()
            ideal=d*min(1.,8192./(float(norm(d))+1.e-6))
            clip_rel=float(norm(clipped-ideal)/norm(ideal))
            assert clip_rel<1.e-4
            data=dict(i=i,blocked=blocked,masked_nonzero=0,ref=float(norm(d)),exact=float(norm(exact)),norm=float(self.norm),
                      clipped=float(norm(clipped)),clip_rel=clip_rel,
                      delta=float(norm(self.w.cpu().double()-before)),lt=metrics)
            points[i]=data,[x.clone() for x in (*self.states,self.d,self.low)]
        return points

    def product(self,batch,key,stream=None):
        x,y,_=batch
        j=self.slot[x.data_ptr()]
        self.lib.select_lt(j)
        t=TIMES[j]
        z=self.hidden[j]
        g=self.residuals[j]
        dz=self.slots[j]
        if self.use[j]:
            rc=self.lib.run_plan(1,stream,-1,self.w1.data_ptr(),x.data_ptr(),None,z.data_ptr())
            assert rc==0
        else:
            torch.mm(x,self.w1.T,out=z)
            z.relu_()
        status=self.lib.run_plan(0,stream,-1,self.w2.data_ptr(),z.data_ptr(),y.data_ptr(),g.data_ptr())
        assert status==0
        self.rows,kind=routing(t,self.policy)
        k=t-self.rows
        self.lib.gemm(k,512,256,g.data_ptr(),z.data_ptr(),self.d2.data_ptr())
        if self.rows:
            if stream is None:
                a,b=g[k:].float(),z[k:].float()
                for ga,zb in zip(a,b):
                    self.d2.add_(ga[:,None]*zb[None,:])
            else:
                self.code=100*self.rows+kind
                self.tail=g[k:].data_ptr(),z[k:].data_ptr()
        torch.mm(g,self.w2,out=dz)
        width=WIDTHS[self.policy]
        if stream is None or width==0:
            dz.masked_fill_(z<=0,0.)
        elif width==-1:
            torch.ops.aten.threshold_backward.grad_input(dz,z,0,grad_input=dz)
        else:
            self.lib.mask_launch(width,stream,t*512,z.data_ptr(),dz.data_ptr())
        self.lib.gemm(k,512,512,dz.data_ptr(),x.data_ptr(),self.d1.data_ptr())
        if self.rows:
            if stream is None:
                a,b=dz[k:].float(),x[k:].float()
                for ga,xb in zip(a,b):
                    self.d1.add_(ga[:,None]*xb[None,:])
            else:
                self.tail=dz[k:].data_ptr(),x[k:].data_ptr(),*self.tail
        # Both gradients now exist. The caller applies one global clip before AdamW.


    def chunk(self,mode,stream=None,start=0,width=8):
        for batch in self.batches[start:start+width]:
            self.product(batch,mode,stream)
            if stream is None:
                self.update("combo")
            elif self.rows:
                self.lib.schedule_two(CUTOFF[self.policy],self.rows,self.joint,stream,*self.tail,*self.plan)
            else:
                self.lib.schedule_two(CUTOFF[self.policy],0,0,stream,None,None,None,None,*self.plan)


if __name__=="__main__":
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
