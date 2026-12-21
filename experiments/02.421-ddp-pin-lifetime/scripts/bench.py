"""Track CPU preparation, producer submission and tail for genuine DDP windows."""
from datetime import timedelta
from collections import deque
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
from torch.nn.parallel import DistributedDataParallel as DDP

LIB=run_path(str(Path(__file__).resolve().parents[2]/'02.420-ddp-loader-thread-replay/scripts/bench.py'))
OBJ,Network,layout,plan,prepare=(LIB[k] for k in ('OBJ','Network','layout','plan','prepare'))
CASES={f'{pattern}_{mode}':(pattern,'direct') for pattern in ('heavy','mixed')
       for mode in ('loader','pin','bg1','keep1','bg4','keep4')}
clock=time.perf_counter_ns


def counter():
    # Allocator counters are optional on compatibility runtimes.
    try:
        f=getattr(torch.cuda.memory,'host_memory_stats',None)
        if f:
            return {k:int(v) for k,v in f().items() if k in
                    ('allocated_bytes.current','active_bytes.current','allocated_bytes.peak',
                     'active_bytes.peak','reserved_bytes.current','reserved_bytes.peak')}
    except (RuntimeError,NotImplementedError,AttributeError):
        pass
    return {}


class Source:
    def __init__(self,shards,mode,state):
        self.mode=mode
        self.loader=iter(torch.utils.data.DataLoader(shards,batch_size=None,num_workers=0,
                                                     shuffle=False,pin_memory=mode=='pin'))
        self.pending=deque()
        self.device=state['device']
        self.producer_ns=0
        self.calls=0
        self.depth=int(mode[-1]) if mode.startswith(('bg','keep')) else 0
        self.pool=ThreadPoolExecutor(max_workers=1) if mode.startswith('bg') else state['pool']

    def stage(self,pair):
        torch.cuda.set_device(self.device)
        t=clock()
        result=tuple(x.pin_memory() for x in pair)
        self.producer_ns+=clock()-t
        self.calls+=1
        return result

    def __next__(self):
        if not self.depth:
            return next(self.loader)
        while len(self.pending)<=self.depth:
            shard=next(self.loader,None)
            if shard is None:
                break
            self.pending.append(self.pool.submit(self.stage,shard))
        return self.pending.popleft().result()

    def issued(self,i):
        pass

    def finish(self):
        if self.mode.startswith('bg'):
            self.pool.shutdown()
        if self.pending or self.calls not in (0,12):
            raise ValueError('undrained source')
        return dict(work=self.producer_ns,calls=self.calls)


class Timed:
    def __init__(self,src):
        self.source=src
        self.wait=[]

    def __next__(self):
        t=clock()
        value=next(self.source)
        self.wait.append(clock()-t)
        return value


def execute(case,schedule,xs,ys,consumer,stream,host,state):
    pattern,mode=case.split('_')
    base=host[0] if mode=='loader' else host[1]
    left=dist.get_rank()<8
    shards=[tuple(z[i%4,:s[3]] if left else z[i%4,s[3]:] for z in base)
            for i,s in enumerate(schedule)]
    src=state['source'](shards,mode,state)
    timed=Timed(src)
    pipe=LIB['Exchange'](xs,ys,2,True,stream,timed,0,'reuse')
    submit=[]
    def issue(i):
        t=clock()
        pipe.issue(i,schedule[i])
        with torch.cuda.stream(pipe.stream):
            src.issued(i)
        submit.append(clock()-t-timed.wait[-1])
    issue(0)
    for i,spec in enumerate(schedule):
        data=pipe.consume(i)
        if i+1<len(schedule):
            issue(i+1)
        consumer(i,spec,data)
        pipe.release(i)
    result=src.finish()
    torch.cuda.current_stream().wait_stream(pipe.stream)
    return dict(result,fetch=timed.wait,submit=submit)


def run(out,trial,number=421,cases=CASES,steps=12,repeats=7,cross=True,layout=layout,
        width=1024,model=Network,prepare_fn=prepare,source=Source,setup=None):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number if trial=='A' else 1000+number
        torch.manual_seed(seed)
        net=DDP(model(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
        torch.manual_seed(seed+100+(rank%8 if cross else rank//2))
        xs=torch.randn(4,8192,width,device='cuda').bfloat16()
        ys=torch.randn(4,8192,width,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])

        def step(i,spec,data=None):
            opt.zero_grad(set_to_none=True)
            a,b,k=spec[:3]
            net.module.selected=tuple(range(0,k,4))
            x,y=prepare_fn(xs,ys,i,spec) if data is None else data
            loss=OBJ['objective']('manual',net(x),y)/(4096*width)
            loss.backward()
            opt.step()

        @torch.no_grad()
        def reset():
            opt.zero_grad(set_to_none=True)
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
        for i in range(8):
            step(i,refplan)
        sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
        reset()
        for i in range(steps):
            step(i,refplan)
        ref=verify()
        if not ref.norm().item():
            raise ValueError('empty update')
        # Exercise channels and verify sample order before the measured windows.
        cpu=tuple(t.cpu() for t in (xs,ys))
        host=(tuple(t.pin_memory() for t in cpu),cpu)
        assert all(t.is_pinned() for t in host[0]) and not any(t.is_pinned() for t in cpu)
        stream=torch.cuda.Stream()
        state=dict(pool=ThreadPoolExecutor(max_workers=1),device=local,source=source)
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
                    reset()
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    base=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter_ns()
                    trace=execute(case,schedule,xs,ys,step,stream,host,state)
                    submitted=clock()
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter_ns()-start)/1000
                    trace['tail']=clock()-submitted
                    trace['allocator']=counter()
                    peak=torch.cuda.max_memory_allocated()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    del u
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             cross=cross,verified=steps,rep=rep,pos=pos,case=case,buckets=sizes,rel=rel,schedule=schedule,width=width,
                             base=base,peak=peak,total=elapsed,trace=trace,pinned=sum(t.numel()*t.element_size() for t in host[0]))
                    print(json.dumps(row),file=f,flush=True)
        state['pool'].shutdown()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
