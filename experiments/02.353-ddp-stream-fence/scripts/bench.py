"""Measure skew with the local compute stream drained at gradient arrival."""
from datetime import timedelta
import time
import random
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']

CAPS=[4,25,64]
DOSES=[0,250,500,1000,2000,4000,8000]
SITES=['queued','fenced']
REPEATS=11


def sweep(cap,seed,local,rank,x,y,trial,f):
    torch.manual_seed(seed)
    net=DDP(MLP(),device_ids=[local],bucket_cap_mb=cap,gradient_as_bucket_view=True)
    pause_us=0
    wait_us=0

    def pause():
        nonlocal wait_us
        start=time.perf_counter_ns()
        time.sleep(pause_us/1e6)
        wait_us=(time.perf_counter_ns()-start)/1000

    def gradient(grad):
        nonlocal fence_us
        if rank==0:
            if site=='fenced':
                start=time.perf_counter_ns()
                torch.cuda.current_stream().synchronize()
                fence_us=(time.perf_counter_ns()-start)/1000
            if pause_us:
                pause()
        return grad

    handle=net.module.layers[0].weight.register_hook(gradient)

    def step():
        nonlocal wait_us,fence_us
        fence_us=0
        wait_us=0
        net.zero_grad(set_to_none=True)
        dist.barrier()
        torch.cuda.synchronize()
        a=time.perf_counter_ns()
        loss=(net(x)-y).square().mean()
        loss.backward()
        c=time.perf_counter_ns()
        torch.cuda.synchronize()
        end=time.perf_counter_ns()
        return dict(site=site,dose=pause_us,wait=wait_us,fence=fence_us,host=(c-a)/1000,
                    drain=(end-c)/1000,total=(end-a)/1000,loss=loss.item())

    site='queued'
    fence_us=0
    for _ in range(8):
        step()
    ref=torch.cat([p.grad.flatten() for p in net.parameters()])
    if not ref.isfinite().all().item() or not ref.norm().item():
        raise ValueError('invalid reference')
    sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
    rng=random.Random(seed)
    cases=[(s,d) for s in SITES for d in DOSES]
    for i in range(REPEATS):
        rng.shuffle(cases)
        for pos,(site,pause_us) in enumerate(cases):
            r=step()
            actual=torch.cat([p.grad.flatten() for p in net.parameters()])
            r.update(rank=rank,trial=trial,world=dist.get_world_size(),seed=seed,
                     rep=i,pos=pos,cap=cap,buckets=sizes,rel=((actual-ref).norm()/ref.norm()).item())
            print(json.dumps(r),file=f)
        f.flush()
    handle.remove()


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=353 if trial=='A' else 1353
        torch.manual_seed(seed+10)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for cap in CAPS if trial=='A' else CAPS[::-1]:
                sweep(cap,seed,local,rank,x,y,trial,f)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
