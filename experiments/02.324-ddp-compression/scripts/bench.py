"""Compare native DDP against three asynchronous communication hooks."""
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


MODES=['native','fp32','bf16','fp16']


def hook(state,bucket):
    dest=bucket.buffer()
    wire=dest.to(state).div_(dist.get_world_size())
    future=dist.all_reduce(wire,async_op=True).get_future()

    def finish(f):
        result=f.value()[0]
        return result if state==torch.float32 else dest.copy_(result)

    return future.then(finish)


def one(model,opt,x,y):
    opt.zero_grad(set_to_none=True)
    loss=(model(x)-y).square().mean()
    loss.backward()
    opt.step()
    return loss.detach()


def sample(local,seed,x,y,mode):
    torch.manual_seed(seed)
    model=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
    if mode!='native':
        model.register_comm_hook(dict(fp32=torch.float32,bf16=torch.bfloat16,fp16=torch.float16)[mode],hook)
    opt=torch.optim.SGD(model.parameters(),lr=0.1,foreach=False)
    init=weights(model)
    initial=one(model,opt,x,y).item()
    grad=torch.cat([p.grad.flatten() for p in model.parameters()])
    for _ in range(5):
        one(model,opt,x,y)
    times=[]
    for _ in range(7):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start=time.perf_counter_ns()
        for _ in range(5):
            one(model,opt,x,y)
        torch.cuda.synchronize()
        times.append((time.perf_counter_ns()-start)/5000)
    sizes=model._get_ddp_logging_data()['rebuilt_bucket_sizes']
    final=weights(model)
    ref=final.clone()
    dist.broadcast(ref,0)
    if not torch.equal(final,ref) or not torch.isfinite(final).all().item():
        raise ValueError('replicas diverged')
    with torch.no_grad():
        end_loss=(model.module(x)-y).square().mean().item()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU]) as prof:
        one(model,opt,x,y)
        torch.cuda.synchronize()
    calls=sum(e.count for e in prof.key_averages() if e.key=='c10d::allreduce_')
    return dict(mode=mode,us=times,buckets=[int(v) for v in sizes.split(',')],
                initial=initial,final=end_loss,calls=calls),grad,final-init


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=324 if trial=='A' else 1324
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for batch in (128,2048) if trial=='A' else (2048,128):
                torch.manual_seed(seed+100+rank)
                x=torch.randn(batch,1024,device='cuda').bfloat16()
                y=torch.randn(batch,1024,device='cuda')
                samples={m:sample(local,seed,x,y,m) for m in (MODES if trial=='A' else MODES[::-1])}
                _,g0,u0=samples['native']
                for m,(row,g,u) in samples.items():
                    row.update(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,batch=batch,
                               rel_grad=((g-g0).norm()/g0.norm()).item(),
                               rel_update=((u-u0).norm()/u0.norm()).item(),
                               dropped=((g==0)&(g0!=0)).sum().item(),nonzero=g0.count_nonzero().item())
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
