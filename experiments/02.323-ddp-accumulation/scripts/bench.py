"""One SGD update per 2048 rows. Native DDP plus independent counter probe."""
from contextlib import nullcontext
from datetime import timedelta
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


def one(model,opt,parts,mode):
    opt.zero_grad(set_to_none=True)
    for i,(x,y) in enumerate(parts):
        defer=mode=='last' and i+1<len(parts)
        with model.no_sync() if defer else nullcontext():
            loss=(model(x)-y).square().mean()/len(parts)
            loss.backward()
    opt.step()


def sample(local,seed,x,y,k,mode):
    torch.manual_seed(seed)
    model=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    opt=torch.optim.SGD(model.parameters(),lr=0.1,foreach=False)
    parts=list(zip(x.chunk(k),y.chunk(k)))
    init=weights(model)
    with torch.no_grad():
        start_loss=(model.module(x)-y).square().mean().item()
    for _ in range(6):
        one(model,opt,parts,mode)
    times=[]
    for _ in range(7):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        for _ in range(4):
            one(model,opt,parts,mode)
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
    update=final-init
    del ref,final,init
    opt.zero_grad(set_to_none=True)
    torch.cuda.synchronize()
    base=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        one(model,opt,parts,mode)
        torch.cuda.synchronize()
    calls=sum(e.count for e in prof.key_averages() if e.key=='c10d::allreduce_')
    return dict(k=k,mode=mode,us=times,buckets=[int(v) for v in sizes.split(',')],
                initial=start_loss,final=end_loss,calls=calls,
                extra=torch.cuda.max_memory_allocated()-base),update


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=323 if trial=='A' else 1323
        torch.manual_seed(seed+100+rank)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        cases=[(1,'full')]+[(k,m) for k in (2,4,8) for m in ('each','last')]
        rows={}
        updates={}
        for k,m in cases if trial=='A' else reversed(cases):
            row,u=sample(local,seed,x,y,k,m)
            rows[k,m]=row
            updates[k,m]=u
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for key,row in rows.items():
                u=updates[key]
                r=updates[(key[0],'each') if key[0]>1 else (1,'full')]
                full=updates[1,'full']
                row.update(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,
                           rel_same=((u-r).norm()/r.norm()).item(),
                           rel_full=((u-full).norm()/full.norm()).item())
                print(json.dumps(row),file=f)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
