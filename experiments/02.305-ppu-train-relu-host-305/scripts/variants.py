"""Rotate resident training batches through eight fixed shapes in a ReLU network."""
import ctypes as ct
from pathlib import Path
import sys
from time import perf_counter_ns

import torch

sys.path.insert(0,str(Path(__file__).resolve().parents[2]/"02.145-ppu-train-view-boundary/scripts"))
from sweep_view import Sequence as View,Original,Parent,MODES,STEPS,bench,init

TIMES=(515,519,527,535,543,551,555,575)
CASES=("t540_0","t540_1","t540_2","t540_3","t540_4","t540_5","t540_6")
STRATEGIES=[[2,16],[2,1],[2,1],[2,2],[2,2],[2,4],[2,4]]


def routing(t,policy):
    policy=STRATEGIES[policy][0]
    # 0 full, 1 all single-row, 2 all double-row, 3/4 selective.
    if policy==0 or (policy==3 and t>551) or (policy==4 and t>555):
        return 0,0
    return t-511,(1 if policy==1 else 2)


LIMITS=(1024,1024,1024,1024,1024,1024,1024)
JOINT=[1,1,1,1,1,1,1]
CUTOFF=[256,256,256,256,256,256,256]
SEED_OFFSET=4800
WIDTHS=[-1,-1,-1,-1,-1,-1,-1]
ACT=[1,1,1,1,1,1,1]
SHARE=[2,2,2,2,2,2,2]
BANKS=[16,16,16,16,16,16,16]
TRANSFERS=[0,1,1,1,1,1,1]
DEPTH=[0,1,1,2,2,4,4]
AUX=[0,0,1,0,1,0,1]
HOST_PINNED=True


MEASURE_START=False


class Group:
    def __init__(self):
        self.graphs=[]
        self.index=self.next_source=self.submitted=0

    def attach(self,sources,stages,use_aux):
        self.stages=stages
        self.sources=sources
        self.aux=torch.cuda.Stream() if use_aux else None
        if self.aux:
            self.ready=[torch.cuda.Event() for _ in stages]
            self.free=[torch.cuda.Event() for _ in stages]

    def replay(self):
        k=self.index
        if self.stages:
            src=self.sources[self.next_source]
            self.next_source=(self.next_source+1)%len(self.sources)
            if self.aux:
                main=torch.cuda.current_stream()
                if not self.submitted:
                    self.aux.wait_stream(main)
                if self.submitted>=len(self.stages):
                    self.aux.wait_event(self.free[k])
                with torch.cuda.stream(self.aux):
                    self.stages[k].copy_(src,non_blocking=True)
                    self.ready[k].record(self.aux)
                main.wait_event(self.ready[k])
            else:
                self.stages[k].copy_(src,non_blocking=True)
        self.graphs[k].replay()
        if self.aux:
            self.free[k].record(main)
        self.submitted+=1
        self.index=(k+1)%len(self.graphs)


class Sequence(View):
    def reset(self):
        super().reset()
        for group in getattr(self,"graphs",{}).values():
            group.next_source=group.index=group.submitted=0

    def pack(self,x,y):
        buf=torch.cat((x.flatten(),y.flatten())).cuda()
        self.flat.append(buf)
        return buf[:x.numel()].view_as(x),buf[x.numel():].view_as(y)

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
        exact=torch.relu(pool.double()@first.T)@teacher.double().T
        self.inputs=torch.cat([pool[j,:t] for j,t in enumerate(TIMES)])
        self.labels=torch.cat([exact[j,:t] for j,t in enumerate(TIMES)]).bfloat16()
        self.eval_x=pool[8:].double()
        self.oracle=exact[8:]
        self.eval_y=self.oracle.bfloat16().double()
        self.teacher=teacher.double()
        self.flat=[]
        self.a,self.y=self.pack(self.inputs,self.labels)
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
        # Each additional bank uses the same teacher and distinct training rows.
        # Output buffers are reused after a bank is consumed. Inputs are immutable.
        self.extra_banks=[]
        banks=BANKS[self.policy]
        for b in range(1,banks):
            gen=torch.Generator().manual_seed(seed*128+20000+b)
            extra=(torch.randn(sum(TIMES),512,generator=gen)*2).bfloat16()
            labels=(torch.relu(extra.double()@first.T)@self.teacher.T).bfloat16()
            a,y=self.pack(extra,labels)
            self.extra_banks.append((extra,labels,a,y))
            for j,(x,target) in enumerate(zip(a.split(TIMES),y.split(TIMES))):
                self.slot[x.data_ptr()]=j
                self.batches.append((x,target,None))
        self.probe["banks"]=banks
        self.probe["input_bytes"]=sum(TIMES)*768*2*banks
        self.batches*=96//banks
        transfers=TRANSFERS[self.policy]
        depth=DEPTH[self.policy]
        # The original device tensors are retained for the eager correctness reference.
        # Timed graph replay reads new groups only from immutable CPU buffers.
        self.host=[]
        if depth:
            for buf in self.flat:
                src=torch.empty(buf.shape,dtype=buf.dtype,device="cpu",pin_memory=HOST_PINNED)
                src.copy_(buf)
                assert src.is_pinned()==HOST_PINNED and torch.equal(src,buf.cpu())
                self.host.append(src)
        self.probe.update(host_groups=len(self.host),host_pinned=int(HOST_PINNED and depth>0),
                          upload_bytes=96*6635520 if depth else 0)
        self.stages=[self.flat[0].clone() for _ in range(depth)]
        captured=[] if depth else self.batches
        for stage in self.stages:
            n=sum(TIMES)*512
            x=stage[:n].view_as(self.a)
            y=stage[n:].view_as(self.y)
            for j,(a,b) in enumerate(zip(x.split(TIMES),y.split(TIMES))):
                self.slot[a.data_ptr()]=j
                captured.append((a,b,None))
        self.probe.update(transfers=transfers,stage_bytes=depth*sum(TIMES)*768*2,
                          depth=depth,aux=AUX[self.policy])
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
            group.attach(self.host,self.stages,AUX[self.policy])
            reference=self.batches
            self.batches=captured
            for bank in range(copies):
                graph=torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph,stream=stream):
                    self.chunk(key,stream.cuda_stream,bank*8,width)
                group.graphs.append(graph)
            self.batches=reference
            self.graphs[key]=group
            lib.bind_stream(None)
            self.reset()
            torch.cuda.synchronize()
            if MEASURE_START:
                # No disposable graph replay. The very first execution trains the model.
                setup_end=perf_counter_ns()
                self.run(key)
                torch.cuda.synchronize()
                end=perf_counter_ns()
                self.first_state=[v.clone() for v in (*self.states,self.d,self.low,self.dx)]
                self.probe["first"]=dict(setup_ns=setup_end-t,window_ns=end-setup_end,
                                         total_ns=end-t,steps=int(self.step.item()))
            else:
                for _ in range(copies):
                    group.replay()
                torch.cuda.synchronize()
            self.probe["allocated_after"]=torch.cuda.memory_allocated()
            self.probe["reserved_after"]=torch.cuda.memory_reserved()
            self.probe["peak"]=torch.cuda.max_memory_allocated()
            self.setup_us[key]=((setup_end if MEASURE_START else perf_counter_ns())-t)/1000
            assert self.step.item()==(768 if MEASURE_START else 8*copies)
        self.reset()


    def validate(self):
        checks=super().validate()
        if MEASURE_START:
            assert len(MODES)==1
            for x,y in zip((*self.states,self.d,self.low,self.dx),self.first_state,strict=True):
                assert torch.equal(x.reshape(-1).view(torch.uint8),y.reshape(-1).view(torch.uint8))
            self.probe["first"]["byte_diff"]=0
        return checks

    def losses(self):
        if not hasattr(self,"eval_x"):
            return super().losses()
        w=self.low.cpu().double()
        train=torch.relu(self.inputs.double()@w[:512].T)@w[512:].T-self.labels.double()
        test=torch.relu(self.eval_x@w[:512].T)@w[512:].T-self.eval_y
        return float(train.square().mean()),float(test.square().mean())

    def audit_inputs(self):
        for src,buf in zip(self.host,self.flat):
            assert torch.equal(src,buf.cpu())
        for stage,src in zip(self.stages,self.flat[-len(self.stages):]):
            assert torch.equal(stage,src)
        for a,y,x,t in self.extra_banks:
            assert torch.equal(a,x.cpu()) and torch.equal(y,t.cpu())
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
    MEASURE_START=True
    bench(Path(sys.argv[1]),int(sys.argv[2]),CASES,Sequence)
