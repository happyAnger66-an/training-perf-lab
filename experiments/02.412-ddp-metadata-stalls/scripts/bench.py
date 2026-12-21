"""Measure the complete cost of redistributing rows before DDP training."""
from datetime import timedelta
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
CASES={f'rotating_{mode}':('rotating','direct')
       for mode in ('host','device','collect','step','chunk2','chunk3','chunk4','chunk6','chunk12')}
DYN=run_path(str(Path(__file__).resolve().parents[2]/'02.411-ddp-guarded-schedule/scripts/bench.py'))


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
        bx.copy_(x[:4096])
        by.copy_(y[:4096])
    else:
        bx[count:].copy_(x[n:])
        by[count:].copy_(y[n:])
    if mode!='serial':
        for op in work:
            op.wait()
    if mode=='packed' and not send:
        tx.copy_(buf[:nbytes].view(tx.dtype).view_as(tx))
        ty.copy_(buf[nbytes:].view(ty.dtype).view_as(ty))
    return bx,by


def run(out,trial,number=412,cases=CASES,steps=12,repeats=7,cross=True,layout=DYN['layout'],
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

        def step(i,spec):
            opt.zero_grad(set_to_none=True)
            a,b,k=spec[:3]
            net.module.selected=tuple(range(0,k,4))
            x,y=prepare_fn(xs,ys,i,spec)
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
        for key,scheme in cases.items():
            for i in range(steps):
                spec=layout(scheme,rank,i,cross)
                a,b=spec[:2]
                x,y=prepare_fn(xs,ys,i,spec)
                if not torch.equal(x,xs[i%4,a:b]) or not torch.equal(y,ys[i%4,a:b]):
                    raise ValueError('redistribution mismatch')
                del x,y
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
                    mode=case.split('_')[1]
                    local_rows=[s[3] if rank<8 else 8192-s[3] for s in schedule]
                    source=torch.tensor(local_rows,dtype=torch.int64,device='cuda')
                    received=torch.empty(16*steps,dtype=torch.int64,device='cuda')
                    def resolve(i,n):
                        branch='direct'
                        s=plan((range(8),[n],branch),rank,i,True)
                        if s!=schedule[i]:
                            raise ValueError('metadata mismatch')
                        return s
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    start=time.perf_counter_ns()
                    chunk=int(mode[5:]) if mode.startswith('chunk') else 1
                    host_ns=0
                    calls=0
                    for i,spec in enumerate(schedule):
                        tick=time.perf_counter_ns()
                        if mode in ('collect','step') or mode.startswith('chunk'):
                            if i%chunk==0:
                                dest=received[:16*chunk]
                                dist.all_gather_into_tensor(dest,source[i:i+chunk])
                                calls+=1
                                if mode!='collect':
                                    matrix=dest.view(16,chunk).tolist()
                            n=spec[3] if mode=='collect' else matrix[rank%8][i%chunk]
                        elif mode=='device':
                            n=source[i].item()
                            if rank>=8:
                                n=8192-n
                        else:
                            n=spec[3]
                        spec=resolve(i,n)
                        host_ns+=time.perf_counter_ns()-tick
                        step(i,spec)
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
                             base=base,peak=peak,total=elapsed,host_ns=host_ns,calls=calls)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
