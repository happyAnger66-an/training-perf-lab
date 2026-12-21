"""Measure the complete cost of redistributing rows before DDP training."""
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

OBJ=run_path(str(Path(__file__).resolve().parents[2]/'02.382-ddp-loss-lifetime/scripts/bench.py'))
Network=OBJ['LIB']['Network']
P=run_path(str(Path(__file__).resolve().parents[2]/'02.392-ddp-prefix-budget/scripts/predict.py'))
CASES={f'{pattern}_{mode}':(pattern,'direct') for pattern in ('heavy','mixed')
       for mode in ('loader','pin','bg1','bg2','bg4')}
def layout(scheme,rank,i,cross):
    pattern,mode=scheme
    n={'small':4480,'heavy':7168,'mixed':(4352,4160,6656,4320,5248,4416,4224,4480,4608,4096,4288,4736)[(rank%8+i)%12]}[pattern]
    return plan((range(8),[n],mode),rank,i,cross)


def plan(scheme,rank,i,cross=False):
    pairs,sizes,mode=scheme
    pair=rank%8 if cross else rank//2
    side=rank//8 if cross else rank%2
    peer=rank^(8 if cross else 1)
    n=sizes[i%len(sizes)] if pair in pairs else 4096
    cut=n if mode=='local' else 4096
    a,b=(0,cut) if side==0 else (cut,8192)
    k=P['choose'](b-a)
    return [a,b,k,n,peer,mode]


def prepare(xs,ys,i,spec):
    a,b,k,n,peer,mode=spec
    x,y=xs[i%4],ys[i%4]
    if n==4096 or mode in ('oracle','local'):
        return x[a:b].clone(),y[a:b].clone()
    count=n-4096
    send=a==0
    bx=x.new_empty((4096,x.shape[1]))
    by=y.new_empty((4096,y.shape[1]))
    tx,ty=(x[4096:n],y[4096:n]) if send else (bx[:count],by[:count])
    if mode=='packed':
        nbytes=tx.numel()*2
        if send:
            buf=torch.cat([z.view(torch.uint8).flatten() for z in (tx,ty)])
        else:
            buf=torch.empty(3*nbytes,device='cuda',dtype=torch.uint8)
        chunks=[buf]
    elif mode in ('direct','serial'):
        chunks=[tx,ty]
    else:
        raise ValueError(mode)
    work=[dist.isend(z,dst=peer) if send else dist.irecv(z,src=peer) for z in chunks]
    if mode=='serial':
        for op in work:
            op.wait()
    if send:
        bx.copy_(x[:4096],non_blocking=True)
        by.copy_(y[:4096],non_blocking=True)
    else:
        bx[count:].copy_(x[n:],non_blocking=True)
        by[count:].copy_(y[n:],non_blocking=True)
    if mode!='serial':
        for op in work:
            op.wait()
    if mode=='packed' and not send:
        tx.copy_(buf[:nbytes].view(tx.dtype).view_as(tx))
        ty.copy_(buf[nbytes:].view(ty.dtype).view_as(ty))
    return bx,by


class Exchange:
    """One consumer stream, one producer, fixed-capacity slots per rank."""
    def __init__(self,xs,ys,slots,overlap,stream,host,capacity,variant):
        self.source=host
        self.pinned=variant!='pageable'
        self.staging=None
        self.reuse=True
        self.split=False
        if host and not self.reuse and dist.get_rank()<8:
            self.staging=(xs.new_empty((capacity,1024)),ys.new_empty((capacity,1024)))
        self.buffers=[(xs.new_empty((4096,xs.size(-1))),ys.new_empty((4096,ys.size(-1))))
                      for _ in range(slots)]
        self.ready=[torch.cuda.Event() for _ in range(slots)]
        self.free=[torch.cuda.Event() for _ in range(slots)]
        self.stream=stream if overlap else torch.cuda.current_stream()
        self.stream.wait_stream(torch.cuda.current_stream())

    def issue(self,i,spec):
        a,b,k,n,peer,mode=spec
        assert b-a==4096 and mode=='direct' and n>=4096
        slot=i%len(self.buffers)
        with torch.cuda.stream(self.stream):
            if i>=len(self.buffers):
                self.stream.wait_event(self.free[slot])
            bx,by=self.buffers[slot]
            x,y=next(self.source)
            if x.is_pinned()!=self.pinned or y.is_pinned()!=self.pinned:
                raise ValueError('unexpected pin state')
            if x.size(0)!=(n if a==0 else 8192-n) or x.shape!=y.shape:
                raise ValueError('wrong host shard')
            count=n-4096
            ops=[]
            if count:
                if a==0:
                    data=(x[4096:n],y[4096:n])
                    storage=(bx,by) if self.reuse else self.staging
                    data=tuple(buf[:count].copy_(z,non_blocking=True)
                               for buf,z in zip(storage,data))
                    ops=[dist.isend(t,dst=peer) for t in data]
                else:
                    ops=[dist.irecv(t[:count],src=peer) for t in (bx,by)]
            if a==0:
                if self.reuse:
                    if self.split:
                        bx[count:].copy_(x[count:4096],non_blocking=True)
                        by[count:].copy_(y[count:4096],non_blocking=True)
                    for op in ops:
                        op.wait()
                    ops=[]
                if self.split:
                    bx[:count].copy_(x[:count],non_blocking=True)
                    by[:count].copy_(y[:count],non_blocking=True)
                    self.ready[slot].record()
                    return
                bx.copy_(x[:4096],non_blocking=True)
                by.copy_(y[:4096],non_blocking=True)
            else:
                bx[count:].copy_(x,non_blocking=True)
                by[count:].copy_(y,non_blocking=True)
            for op in ops:
                op.wait()
            self.ready[slot].record()

    def consume(self,i):
        slot=i%len(self.buffers)
        torch.cuda.current_stream().wait_event(self.ready[slot])
        return self.buffers[slot]

    def release(self,i):
        self.free[i%len(self.buffers)].record()


def prefetch(shards,depth,device):
    # One producer owns all pin operations. The consumer keeps the usual H2D stream.
    def stage(pair):
        torch.cuda.set_device(device)
        return tuple(t.pin_memory() for t in pair)
    with ThreadPoolExecutor(max_workers=1) as pool:
        pending=deque()
        for shard in shards:
            pending.append(pool.submit(stage,shard))
            if len(pending)>depth:
                yield pending.popleft().result()
        while pending:
            yield pending.popleft().result()


def execute(case,schedule,xs,ys,consumer,stream,host):
    pattern,mode=case.split('_')
    overlap=mode!='single'
    base=host[0] if mode=='loader' else host[1]
    left=dist.get_rank()<8
    shards=[tuple(z[i%4,:s[3]] if left else z[i%4,s[3]:] for z in base)
            for i,s in enumerate(schedule)]
    if mode in ('loader','pageable','pin'):
        host=iter(torch.utils.data.DataLoader(shards,batch_size=None,num_workers=0,
                                             shuffle=False,pin_memory=mode=='pin'))
    else:
        loader=torch.utils.data.DataLoader(shards,batch_size=None,num_workers=0,
                                           shuffle=False,pin_memory=False)
        host=prefetch(loader,int(mode[2:]),torch.cuda.current_device())
    pipe=Exchange(xs,ys,2 if mode!='single' else 1,overlap,stream,
                  host,max(s[3]-4096 for s in schedule),mode)
    if overlap:
        pipe.issue(0,schedule[0])
    for i,spec in enumerate(schedule):
        if not overlap:
            pipe.issue(i,spec)
        data=pipe.consume(i)
        if overlap and i+1<len(schedule):
            pipe.issue(i+1,schedule[i+1])
        consumer(i,spec,data)
        pipe.release(i)
    if mode.startswith('bg'):
        host.close()
    # Ensure last uses have joined the allocation stream before release.
    torch.cuda.current_stream().wait_stream(pipe.stream)


def run(out,trial,number=420,cases=CASES,steps=12,repeats=7,cross=True,layout=layout,
        width=1024,model=Network,prepare_fn=prepare):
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
        def check(i,spec,data):
            x,y=data
            a,b=spec[:2]
            if not torch.equal(x,xs[i%4,a:b]) or not torch.equal(y,ys[i%4,a:b]):
                raise ValueError('redistribution mismatch')

        for key,scheme in cases.items():
            schedule=[layout(scheme,rank,i,cross) for i in range(steps)]
            execute(key,schedule,xs,ys,check,stream,host)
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
                    execute(case,schedule,xs,ys,step,stream,host)
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter_ns()-start)/1000
                    peak=torch.cuda.max_memory_allocated()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    del u
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             cross=cross,verified=steps,rep=rep,pos=pos,case=case,buckets=sizes,rel=rel,schedule=schedule,width=width,
                             base=base,peak=peak,total=elapsed,pinned=sum(t.numel()*t.element_size() for t in host[0]))
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
