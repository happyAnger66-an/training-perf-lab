"""Measure DDP updates separately from isolated exact-bucket reductions."""
from datetime import timedelta
import json
import os
from pathlib import Path
from runpy import run_path
import sys
import time

import torch
from torch import distributed as dist, nn
from torch.nn.parallel import DistributedDataParallel as DDP

OLD = run_path(str(Path(__file__).resolve().parents[2]/'02.324-ddp-compression/scripts/bench.py'))
DTYPES = {'fp32':torch.float32, 'bf16':torch.bfloat16, 'fp16':torch.float16}


class SmallMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList(nn.Linear(256,256,bias=False) for _ in range(16))

    def forward(self,x):
        for layer in self.layers:
            x = x + layer(x).relu()*0.125
        return x


class Buffer:
    """Reuse the training hook on a standalone tensor of the same shape."""
    def __init__(self,tensor):
        self.tensor = tensor

    def buffer(self):
        return self.tensor


def measure(step,device):
    times = []
    for _ in range(7):
        dist.barrier()
        if device.type=='cuda':
            torch.cuda.synchronize()
        start=time.perf_counter_ns()
        for _ in range(5):
            step()
        if device.type=='cuda':
            torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-start)/5000)
    return times


def isolated(sizes,dtype,device,full):
    """Issue all buckets in order, then wait. No backward computation here."""
    tensors=[torch.empty(n//4,device=device,dtype=torch.float32 if full else dtype)
             for n in sizes]
    buckets=[Buffer(x) for x in tensors]

    def reduce():
        if full:
            jobs=[OLD['hook'](dtype,b) for b in buckets]
        else:
            jobs=[dist.all_reduce(x,async_op=True) for x in tensors]
        for job in jobs:
            job.wait()

    # Known nonzero pattern verifies SUM vs MEAN. Zero buffers avoid repeated
    # unscaled SUM overflow during timed replays.
    world=dist.get_world_size()
    # At 128 ranks an intermediate sum of rank IDs can round in BF16.
    # Equal ones give exactly representable sums at every tree level.
    value=1 if world>16 else dist.get_rank()+1
    for x in tensors:
        x.fill_(value)
    reduce()
    expected=(1 if world>16 else (world+1)/2) * (1 if full else world)
    if not all((x==expected).all().item() for x in tensors):
        raise ValueError('standalone reduction mismatch')
    for x in tensors:
        x.zero_()
    for _ in range(5):
        reduce()
    return measure(reduce,device)


def train(mode,seed,x,y):
    torch.manual_seed(seed)
    gpu=x.is_cuda
    model=DDP(OLD['MLP']() if gpu else SmallMLP(),
              device_ids=[x.device.index] if gpu else None,
              bucket_cap_mb=25 if gpu else 1,gradient_as_bucket_view=True)
    if mode!='native':
        model.register_comm_hook(DTYPES[mode],OLD['hook'])
    opt=torch.optim.SGD(model.parameters(),lr=0.1,foreach=False)
    initial=OLD['weights'](model)

    def step():
        return OLD['one'](model,opt,x,y)

    loss=step().item()
    grad=torch.cat([p.grad.flatten() for p in model.parameters()])
    for _ in range(5):
        step()
    elapsed=measure(step,x.device)
    final=OLD['weights'](model)
    ref=final.clone()
    dist.broadcast(ref,0)
    if not torch.equal(final,ref) or not torch.isfinite(final).all().item():
        raise ValueError('replicas diverged')
    with torch.no_grad():
        end=(model.module(x)-y).square().mean().item()
    sizes=[int(s) for s in model._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
    if sum(sizes)!=initial.numel()*4:
        raise ValueError('layout mismatch')
    row=dict(mode=mode,step_us=elapsed,buckets=sizes,initial=loss,final=end)
    return row,grad,final-initial


def main(out,trial,cpu):
    local=int(os.environ['LOCAL_RANK'])
    if cpu:
        torch.set_num_threads(1)
        device=torch.device('cpu')
    else:
        torch.cuda.set_device(local)
        device=torch.device('cuda',local)
    dist.init_process_group('gloo' if cpu else 'nccl',timeout=timedelta(seconds=100))
    try:
        rank,world=dist.get_rank(),dist.get_world_size()
        seed=1524 if trial=='B' else 524
        torch.manual_seed(seed+100+rank)
        shape=(128,256) if cpu else (2048,1024)
        x=torch.randn(*shape,device=device)
        if not cpu:
            x=x.bfloat16()
        y=torch.randn(*shape,device=device)
        order = dict(A='0123',B='3210',C='0132',D='1203',E='2310',F='3021')
        modes=[['native',*DTYPES][int(i)] for i in order[trial]]
        samples={m:train(m,seed,x,y) for m in modes}
        _,g0,u0=samples['native']
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for mode,(row,g,u) in samples.items():
                row.update(rank=rank,world=world,trial=trial,seed=seed,torch=torch.__version__,
                           backend=dist.get_backend(),device=device.type,shape=shape,
                           grad_pct=(100*(g-g0).norm()/g0.norm()).item(),
                           update_pct=(100*(u-u0).norm()/u0.norm()).item(),
                           dropped=((g==0)&(g0!=0)).sum().item(),nonzero=g0.count_nonzero().item())
                if mode!='native':
                    for full in ([False,True] if trial in 'ACE' else [True,False]):
                        row['hook_us' if full else 'wire_us']=isolated(
                            row['buckets'],DTYPES[mode],device,full)
                print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main(Path(sys.argv[1]),sys.argv[2],sys.argv[3:]==['--cpu'])
