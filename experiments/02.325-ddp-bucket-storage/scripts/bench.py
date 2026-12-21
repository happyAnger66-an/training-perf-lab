"""Distinguish allocator peaks and gradient storage identity."""
from contextlib import nullcontext
from datetime import timedelta
import gc
import json
import os
from pathlib import Path
from runpy import run_path
import sys
import time

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']


def weights(model):
    return torch.cat([p.detach().flatten() for p in model.parameters()])


def storage(model):
    return [p.grad.untyped_storage().data_ptr() if p.grad is not None else None
            for p in model.parameters()]


def probe(model,previous):
    torch.cuda.synchronize()
    ptr=storage(model)
    return dict(live=torch.cuda.memory_allocated(),peak=torch.cuda.max_memory_allocated(),
                views=sum(p.grad is not None and p.grad._base is not None for p in model.parameters()),
                reused=sum(a==b and a is not None for a,b in zip(ptr,previous)),
                stores=len(set(ptr)-{None}))


def one(model,opt,parts,mode,none,trace=None):
    if trace is not None:
        previous=storage(model)
        torch.cuda.reset_peak_memory_stats()
        trace.append(probe(model,previous))
    opt.zero_grad(set_to_none=none)
    if trace is not None:
        trace.append(probe(model,previous))
    for i,(x,y) in enumerate(parts):
        defer=mode=='last' and i+1<len(parts)
        with model.no_sync() if defer else nullcontext():
            loss=(model(x)-y).square().mean()/len(parts)
            loss.backward()
        if trace is not None:
            trace.append(probe(model,previous))
    opt.step()
    if trace is not None:
        trace.append(probe(model,previous))


def sample(local,seed,x,y,view,none,mode):
    gc.collect()
    k=4
    torch.manual_seed(seed)
    model=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=view)
    opt=torch.optim.SGD(model.parameters(),lr=0.1,foreach=False)
    parts=list(zip(x.chunk(k),y.chunk(k)))
    init=weights(model)
    with torch.no_grad():
        start_loss=(model.module(x)-y).square().mean().item()
    for _ in range(6):
        one(model,opt,parts,mode,none)
    times=[]
    for _ in range(7):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        for _ in range(4):
            one(model,opt,parts,mode,none)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-start)/4000)
    sizes=model._get_ddp_logging_data()['rebuilt_bucket_sizes']
    final=weights(model)
    ref=final.clone()
    dist.broadcast(ref,0)
    if not torch.equal(final,ref) or not torch.isfinite(final).all().item():
        raise ValueError('replicas diverged')
    with torch.no_grad():
        end_loss=(model.module(x)-y).square().mean().item()
    update=(final-init).cpu()
    del ref,final,init
    trace=[]
    one(model,opt,parts,mode,none,trace)
    return dict(view=view,none=none,mode=mode,us=times,buckets=[int(v) for v in sizes.split(',')],
                initial=start_loss,final=end_loss,trace=trace),update


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=325 if trial=='A' else 1325
        torch.manual_seed(seed+100+rank)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        cases=[(v,n,m) for v in (True,False) for n in (True,False) for m in ('each','last')]
        ref=None
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for key in cases if trial=='A' else reversed(cases):
                row,u=sample(local,seed,x,y,*key)
                if ref is None:
                    ref=u
                row.update(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,
                           rel=((u-ref).norm()/ref.norm()).item())
                print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
