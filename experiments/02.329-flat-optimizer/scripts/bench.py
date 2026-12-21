"""Flat parameters. Serialize backward, gradient exchange, AdamW, then weight exchange."""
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
from torch import nn

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']
MODES=['full','ar','rs']


def nbytes(tensors):
    return sum(t.numel()*t.element_size() for t in tensors)


def vector(params):
    return torch.cat([p.detach().flatten() for p in params])


class FlatMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.flat=nn.Parameter(vector(MLP().parameters()))

    def forward(self,x):
        for w in self.flat.view(16,1024,1024).unbind():
            x=x+nn.functional.linear(x,w.bfloat16()).relu()*0.125
        return x.float()


def sample(mode,x,y,local,seed):
    gc.collect()
    torch.manual_seed(seed)
    model=FlatMLP()
    flat=model.flat
    params=[flat]
    world=dist.get_world_size()
    rank=dist.get_rank()
    dist.broadcast(flat.detach(),0)
    owned=flat if mode=='full' else nn.Parameter(flat.detach().chunk(world)[rank])
    opt=torch.optim.AdamW([owned],lr=1e-4,foreach=False,fused=False)
    initial=flat.detach().cpu()

    def step(events=None):
        if events:
            events[0].record()
        opt.zero_grad(set_to_none=True)
        model.zero_grad(set_to_none=True)
        loss=(model(x)-y).square().mean()
        loss.backward()
        if events:
            events[1].record()
        if mode=='rs':
            owned.grad=torch.empty_like(owned)
            dist.reduce_scatter_tensor(owned.grad,flat.grad)
            owned.grad.div_(world)
        else:
            dist.all_reduce(flat.grad)
            flat.grad.div_(world)
            if mode=='ar':
                owned.grad=flat.grad.chunk(world)[rank]
        if events:
            events[2].record()
        opt.step()
        if events:
            events[3].record()
        if mode!='full':
            dist.all_gather_into_tensor(flat.detach(),owned.detach().clone())
        if events:
            events[4].record()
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
    reduced=nbytes([owned.grad if mode=='rs' else flat.grad])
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
        last=(model(x)-y).square().mean().item()
    if not 0<last<first:
        raise ValueError("loss did not decrease")
    torch.cuda.synchronize()
    live=torch.cuda.memory_allocated()
    opt.zero_grad(set_to_none=True)
    model.zero_grad(set_to_none=True)
    cleared=torch.cuda.memory_allocated()
    torch.cuda.reset_peak_memory_stats()
    parts=[]
    for _ in range(5):
        events=[torch.cuda.Event(enable_timing=True) for _ in range(5)]
        step(events)
        torch.cuda.synchronize()
        parts.append([a.elapsed_time(b)*1000 for a,b in zip(events,events[1:])])
    return dict(mode=mode,us=times,parts=parts,reduced=reduced,params=nbytes(params),grads=grads,moments=moments,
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
        seed=329 if trial=='A' else 1329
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
