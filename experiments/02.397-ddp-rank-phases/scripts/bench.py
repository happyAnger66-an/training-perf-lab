"""Measure prefix checkpoint policies on a shared pair of DDP input shards."""
from datetime import timedelta
from pathlib import Path
from runpy import run_path
from contextlib import nullcontext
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
GROUPS={'one':[0],'all':list(range(8))}
CASES={f'{name}_{k}_{sync}':(pairs,k) for name,pairs in GROUPS.items()
       for k in (8,'local') for sync in ('ddp','deferred')}


def plan(scheme,rank,i):
    pairs,mode=scheme
    n=7168 if rank//2 in pairs else 4096
    start,end=(0,n) if rank%2==0 else (n,8192)
    if isinstance(mode,int):
        k=mode
    elif mode=='local':
        k=P['choose'](end-start)
    elif mode=='uniform':
        k=P['choose'](n)
    else:
        raise ValueError('unknown policy')
    return start,end,k


def run(out,trial,number=397,cases=CASES,steps=8,repeats=5,layout=plan,width=1024,model=Network):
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
        torch.manual_seed(seed+100+rank//2)
        xs=torch.randn(4,8192,width,device='cuda').bfloat16()
        ys=torch.randn(4,8192,width,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])

        marks=[[torch.cuda.Event(enable_timing=True) for _ in range(5)] for i in range(steps)]
        def step(i,spec,defer=False):
            e=marks[i]
            e[0].record()
            opt.zero_grad(set_to_none=True)
            a,b,k=spec
            net.module.selected=tuple(range(0,k,4))
            x=xs[i%4,a:b].clone()
            y=ys[i%4,a:b].clone()
            with net.no_sync() if defer else nullcontext():
                loss=OBJ['objective']('manual',net(x),y)/(4096*width)
                e[1].record()
                loss.backward()
                e[2].record()
            if defer:
                for p in net.parameters():
                    dist.all_reduce(p.grad)
                    p.grad.div_(16)
            e[3].record()
            opt.step()
            e[4].record()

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

        refplan=plan(([],0),rank,0)
        for i in range(8):
            step(i,refplan)
        sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
        reset()
        for i in range(steps):
            step(i,refplan)
        ref=verify()
        if not ref.norm().item():
            raise ValueError('empty update')
        order=list(cases)
        if trial=='B':
            order.reverse()
        rng=random.Random(seed)
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(repeats):
                rng.shuffle(order)
                for pos,case in enumerate(order):
                    schedule=[layout(cases[case],rank,i) for i in range(steps)]
                    reset()
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    base=torch.cuda.memory_allocated()
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter_ns()
                    for i,spec in enumerate(schedule):
                        step(i,spec,case.endswith("_deferred"))
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter_ns()-start)/1000
                    peak=torch.cuda.max_memory_allocated()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    del u
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             rep=rep,pos=pos,case=case,buckets=sizes,rel=rel,schedule=schedule,width=width,
                             events=[[a.elapsed_time(b)*1000 for a,b in zip(es,es[1:])] for es in marks],
                             base=base,peak=peak,total=elapsed)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
