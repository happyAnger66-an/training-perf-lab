"""Cross optimizer implementation with ownership in native DDP."""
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
MODES=['full','gather','foreach','foreach_shard','fused','fused_shard']


def nbytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


def vector(params):
    return torch.cat([p.detach().flatten() for p in params])


@torch.no_grad()
def publish(mode,params,local):
    if mode=='gather':
        src=vector(local)
        dest=torch.empty(src.numel()*dist.get_world_size(),device=src.device,dtype=src.dtype)
        dist.all_gather_into_tensor(dest,src)
        for p,q in zip(params,dest.chunk(len(params))):
            p.copy_(q.view_as(p))


def sample(mode,x,y,local,seed):
    gc.collect()
    torch.manual_seed(seed)
    model=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    params=list(model.parameters())
    per=16//dist.get_world_size()
    offset=dist.get_rank()*per
    shard=mode=='gather' or mode.endswith('_shard')
    owned=params[offset:offset+per] if shard else params
    opt=torch.optim.AdamW(owned,lr=1e-4,foreach=mode.startswith('foreach'),fused=mode.startswith('fused'))
    initial=vector(params).cpu()

    def step(events=None):
        if events:
            events[0].record()
        model.zero_grad(set_to_none=True)
        loss=(model(x)-y).square().mean()
        loss.backward()
        if events:
            events[1].record()
        opt.step()
        if events:
            events[2].record()
        if shard:
            publish('gather',params,owned)
        if events:
            events[3].record()
        return loss.detach()

    first=step().item()
    for _ in range(5):
        step()
    times=[]
    for _ in range(7):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        for _ in range(5):
            step()
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-start)/5000)
    grads=nbytes(p.grad for p in params)
    moments=nbytes(s[k] for s in opt.state.values() for k in ('exp_avg','exp_avg_sq'))
    counters={int(s['step'].item()) for s in opt.state.values()}
    if counters!={41}:
        raise ValueError("missing updates")
    final=vector(params)
    other=final.clone()
    dist.broadcast(other,0)
    if not torch.equal(other,final) or not final.isfinite().all().item():
        raise ValueError("replicas diverged")
    update=final.cpu()-initial
    del other,final
    with torch.no_grad():
        last=(model.module(x)-y).square().mean().item()
    if not 0<last<first:
        raise ValueError("loss did not decrease")
    torch.cuda.synchronize()
    live=torch.cuda.memory_allocated()
    model.zero_grad(set_to_none=True)
    cleared=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    parts=[]
    for _ in range(5):
        events=[torch.cuda.Event(enable_timing=True) for _ in range(4)]
        step(events)
        torch.cuda.synchronize()
        parts.append([a.elapsed_time(b)*1000 for a,b in zip(events,events[1:])])
    return dict(mode=mode,us=times,parts=parts,params=nbytes(params),grads=grads,moments=moments,
                before=live,cleared=cleared,peak=torch.cuda.max_memory_allocated(),
                initial=first,final=last),update


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=330 if trial=='A' else 1330
        torch.manual_seed(seed+100+rank)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        results={m:sample(m,x,y,local,seed) for m in (MODES if trial=='A' else MODES[::-1])}
        ref=results['full'][1]
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for m,(row,u) in results.items():
                row.update(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,
                           rel=((u-ref).norm()/ref.norm()).item())
                print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
