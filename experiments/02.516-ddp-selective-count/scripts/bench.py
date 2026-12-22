"""Count per-microbatch reductions under five synchronization schedules."""
from contextlib import nullcontext
from datetime import timedelta
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from runpy import run_path
import json
import math
import os
import random
import sys
import time
import torch
import torch.distributed as dist
from torch.distributed.algorithms.ddp_comm_hooks.default_hooks import allreduce_hook
from torch.nn.parallel import DistributedDataParallel as DDP

BASE=run_path(str(Path(__file__).resolve().parents[2]/'02.461-ddp-first-issue/scripts/bench.py'))
Network,prepare,Source,SETUP,KEYS,plan,OBJ,layout,execute,counter,clock=(
    BASE[k] for k in ('Network','prepare','Source','SETUP','KEYS','plan','OBJ','layout','execute','counter','clock'))
SHAPES={4:(1024,)*4,8:(512,)*8}
GROUPS={'b25':25,**{f'm{k}{s}':48 for k in SHAPES for s in 'NZGES'}}
MODES=('e001',)


def policy(group):
    suffix=group[-1]
    return True,suffix not in 'ZGES'


def parts(group):
    if group=='b25':
        return [(0,4096)]
    spans=[]
    left=0
    for n in SHAPES[int(group[1:-1])]:
        spans.append((left,left+n))
        left+=n
    assert left==4096
    return spans


def run(out,trial,number=515,empty=True,observe=False,groups=GROUPS,modes=MODES,steps=12,repeats=7,
        track=False,factory=None,model=Network,setup=SETUP,source=Source,config=policy,split=parts,advance=('e','z')):
    policy={k:(phase,track) for k,phase in [('a','early'),('d','late'),('e','early'),('z','late')]}
    cases={g+'_'+m:('fixed',m) for g in groups for m in modes}
    cross=True
    width=1024
    prepare_fn=prepare
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number if trial=='A' else 1000+number
        models={}
        shared=None
        for g,cap in groups.items():
            if cap==48 and shared is not None:
                models[g]=shared
                continue
            torch.manual_seed(seed)
            net=DDP(model(),device_ids=[local],bucket_cap_mb=cap,gradient_as_bucket_view=config(g)[0])
            opt=torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
            hook=factory(net,g,steps) if factory else None
            models[g]=(net,opt,hook)
            if cap==48:
                shared=models[g]
        net,opt,hook=models['b25']
        torch.manual_seed(seed+100+(rank%8 if cross else rank//2))
        xs=torch.randn(4,8192,width,device='cuda').bfloat16()
        ys=torch.randn(4,8192,width,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])

        phases=None
        events=None
        phase=None

        def collect(state,bucket):
            if events is not None:
                events.append([*phase,bucket.index(),bucket.buffer().numel(),bucket.is_last()])
            return allreduce_hook(state,bucket)

        def step(i,spec,data=None,mark=None,kick=None):
            nonlocal phase
            opt.zero_grad(set_to_none=clear)
            a,b,k=spec[:3]
            net.module.selected=tuple(range(0,k,4))
            x,y=prepare_fn(xs,ys,i,spec) if data is None else data
            for idx,(left,right) in enumerate(spans):
                last=idx==len(spans)-1
                sync=(last or strategy=='E' or (strategy=='G' and i==0)
                      or (strategy=='S' and i==0 and idx==0))
                with nullcontext() if sync else net.no_sync():
                    loss=OBJ['objective']('manual',net(x[left:right]),y[left:right])/(4096*width)
                    if mark and last:
                        mark('forward')
                        kick('forward')
                    phase=(i,idx)
                    loss.backward()
                    if phases is not None and i<2:
                        sizes={p.grad.untyped_storage().data_ptr():p.grad.untyped_storage().nbytes()
                               for p in net.parameters() if p.grad is not None}
                        phases.append([i,idx,net.require_backward_grad_sync,sorted(sizes.values())])
                    if mark and last:
                        mark('backward')
                        kick('backward')
            opt.step()

        @torch.no_grad()
        def reset():
            opt.zero_grad(set_to_none=clear)
            for p,v in zip(net.parameters(),initial):
                p.copy_(v)

        @torch.no_grad()
        def verify():
            vec=torch.cat([p.detach().flatten() for p in net.parameters()])
            peer=vec.clone()
            dist.broadcast(peer,src=0)
            if not torch.equal(vec,peer) or not vec.isfinite().all().item():
                raise ValueError('replica mismatch')
            return vec-origin

        refplan=plan(([],[4096],'oracle'),rank,0,cross)
        layouts={}
        refs={}
        for g,(net,opt,hook) in models.items():
            strategy=g[-1]
            view,clear=config(g)
            spans=split(g)
            reset()
            for i in range(8):
                step(i,refplan)
            layouts[g]=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
            reset()
            for i in range(steps):
                step(i,refplan)
            refs[g]=verify()
            opt.zero_grad(set_to_none=clear)
            if not refs[g].norm().item():
                raise ValueError('empty update')
        # All device oracles above used native DDP. Replace only the split model.
        torch.manual_seed(seed)
        net=DDP(model(),device_ids=[local],bucket_cap_mb=48,gradient_as_bucket_view=True)
        net.register_comm_hook(dist.group.WORLD,collect)
        opt=torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
        shared=(net,opt,None)
        for g in groups:
            if g!='b25':
                models[g]=shared
        spans=parts('m4N')
        strategy,clear='N',True
        reset()
        for i in range(8):
            step(i,refplan)
        recorded=list(map(int,net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')))
        if recorded!=[48*2**20,16*2**20]:
            raise ValueError('hooked layout mismatch')
        # Exercise channels and verify sample order before the measured windows.
        cpu=tuple(t.cpu() for t in (xs,ys))
        host=(tuple(t.pin_memory() for t in cpu),cpu)
        assert all(t.is_pinned() for t in host[0]) and not any(t.is_pinned() for t in cpu)
        stream=torch.cuda.Stream()
        state=dict(pool=ThreadPoolExecutor(max_workers=1),device=local,source=source,policy=policy,advance=advance)
        state['zero']=torch.cuda.Event(enable_timing=True)
        state['events2']={k:[torch.cuda.Event(enable_timing=True) for _ in range(steps)] for k in KEYS}
        state['zero'].record()
        for series in state['events2'].values():
            for e in series:
                e.record()
        if setup:
            setup(state,rank,steps)
        def check(i,spec,data):
            x,y=data
            a,b=spec[:2]
            if not torch.equal(x,xs[i%4,a:b]) or not torch.equal(y,ys[i%4,a:b]):
                raise ValueError('redistribution mismatch')

        for key,scheme in cases.items():
            schedule=[layout(scheme,rank,i,cross) for i in range(steps)]
            execute(key,schedule,xs,ys,check,stream,host,state)
            torch.cuda.synchronize()
            dist.barrier()
        order=list(cases)
        if trial=='B':
            order.reverse()
        rng=random.Random(seed)
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(repeats):
                rng.shuffle(order)
                for pos,case in enumerate(order):
                    schedule=[layout(cases[case],rank,i,cross) for i in range(steps)]
                    group=case.split('_')[0]
                    net,opt,hook=models[group]
                    strategy=group[-1]
                    view,clear=config(group)
                    spans=split(group)
                    ref=refs[group]
                    sizes=layouts[group]
                    opt.zero_grad(set_to_none=True)
                    reset()
                    step(0,refplan)
                    if empty:
                        opt.zero_grad(set_to_none=True)
                    reset()
                    storages=sorted({p.grad.untyped_storage().data_ptr():p.grad.untyped_storage().nbytes()
                                      for p in net.parameters() if p.grad is not None}.values(),reverse=True)
                    if hook:
                        hook.begin(state['zero'])
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    phases=[] if observe else None
                    if observe:
                        begin=net._get_ddp_logging_data()['iteration']
                    base=torch.cuda.memory_allocated()
                    requested=torch.cuda.memory_stats()['requested_bytes.all.current']
                    torch.cuda.reset_peak_memory_stats()
                    events=[]
                    start=time.perf_counter_ns()
                    trace=execute(case,schedule,xs,ys,step,stream,host,state,True)
                    submitted=clock()
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter_ns()-start)/1000
                    trace['tail']=clock()-submitted
                    if trace['tracked']:
                        for key in ('refill','bounds'):
                            trace[key]=[[a-start,b-start] for a,b in trace[key]]
                        trace['gpu']={k:[round(1000*state['zero'].elapsed_time(e),3) for e in events]
                                      for k,events in state['events2'].items()}
                    if hook:
                        trace['communication']=hook.end()
                    trace['allocator']=counter()
                    peak=torch.cuda.max_memory_allocated()
                    reqpeak=torch.cuda.memory_stats()['requested_bytes.all.peak']
                    diagnostic=None
                    if observe:
                        diagnostic=dict(phases=phases,iterations=net._get_ddp_logging_data()['iteration']-begin)
                        phases=None
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    full=((u-refs['b25']).norm()/refs['b25'].norm()).item()
                    del u
                    opt.zero_grad(set_to_none=clear)
                    row=dict(events=events,rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             cap=groups[group],cross=cross,verified=steps,rep=rep,pos=pos,case=case,buckets=sizes,rel=rel,schedule=schedule,width=width,
                             storages=storages,spans=spans,each=strategy=='E',full=full,view=view,clear=clear,
                             diagnostic=diagnostic,strategy=strategy,empty=empty,models=len({id(v[0]) for v in models.values()}),
                             requested=requested,reqpeak=reqpeak,base=base,peak=peak,total=elapsed,trace=trace,pinned=sum(t.numel()*t.element_size() for t in host[0]))
                    events=None
                    print(json.dumps(row),file=f,flush=True)
        state['pool'].shutdown()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
