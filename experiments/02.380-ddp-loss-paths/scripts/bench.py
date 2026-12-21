"""Account for input preparation and active allocation inside each training window."""
from datetime import timedelta
import time
import random
import math
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

Network=run_path(str(Path(__file__).resolve().parents[2]/'02.379-ddp-backward-peaks/scripts/bench.py'))['Network']

STEPS=1
REPEATS=5
CASES={f'{place}_{path}':(place,path) for place in ['plain','head','tail','all']
       for path in ['square','mse','diff']}


class SquaredSum(torch.autograd.Function):
    """Only for first derivatives of predictions with fixed targets."""
    @staticmethod
    def forward(ctx,pred,y):
        diff=pred-y
        ctx.save_for_backward(diff)
        return diff.square().sum()

    @staticmethod
    def backward(ctx,g):
        diff,=ctx.saved_tensors
        return diff*(2*g),None


def objective(path,pred,y):
    if path=='square':
        return (pred-y).square().sum()
    if path=='mse':
        return torch.nn.functional.mse_loss(pred,y,reduction='sum')
    if path=='diff':
        return SquaredSum.apply(pred,y)
    raise ValueError(path)


def run(out,trial,number=380,cases=CASES,steps=STEPS,repeats=REPEATS,trace=True,
        heavy=7168,width=1024,model=Network,loss_fn=objective):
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
        opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
        torch.manual_seed(seed+100+rank//2)
        n=heavy if rank%2==0 else 8192-heavy
        torch.manual_seed(seed+100+rank)
        x=torch.randn(n,width,device='cuda').bfloat16()
        y=torch.randn(n,width,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])
        def step(path,monitor):
            opt.zero_grad(set_to_none=True)
            net.module.trace={} if monitor else None
            loss=loss_fn(path,net(x),y)/(4096*width)
            if monitor:
                net.module.mark('forward')
            loss.backward()
            if monitor:
                net.module.mark('block1')
            opt.step()
            if monitor:
                net.module.mark('sgd')
            return net.module.trace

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

        for i in range(8):
            step('square',False)
        sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
        reset()
        for i in range(steps):
            step('square',False)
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
                    place,path=cases[case]
                    net.module.selected={'plain':(),'head':(0,4),'tail':(8,12),'all':(0,4,8,12)}[place]
                    reset()
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    base=torch.cuda.memory_allocated()-6*n*width
                    torch.cuda.reset_peak_memory_stats()
                    start=time.perf_counter_ns()
                    for i in range(steps):
                        phases=step(path,trace)
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter_ns()-start)/1000
                    peak=max(phases.values()) if trace else torch.cuda.max_memory_allocated()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    del u
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             rep=rep,pos=pos,case=case,buckets=sizes,rel=rel,n=n,width=width,
                             base=base,peak=peak,phases=phases,total=elapsed)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
