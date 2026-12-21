"""Track gradient direction and cumulative drift under skewed weighting."""
from datetime import timedelta
import time
import random
import math
from contextlib import nullcontext
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']

def run(out,trial,number=370):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number if trial=='A' else 1000+number
        torch.manual_seed(seed)
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
        torch.manual_seed(seed+100+rank//2)
        xs=torch.randn(4,2,4096,1024,device='cuda').bfloat16()
        ys=torch.randn(4,2,4096,1024,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])
        rates=[0.01,0.1]
        groups=[(lr,bias,key) for lr in rates for bias in (0.,3.) for key in ('fixed_global','fixed_local')]
        if trial=='B':
            groups.reverse()

        def collect(key,bias,lr):
            with torch.no_grad():
                for p,v in zip(net.parameters(),initial):
                    p.copy_(v)
                opt.param_groups[0]['lr']=lr
                targets=ys.clone()
                targets[:,:,3584:]+=bias
            states={}
            for i in range(16):
                opt.zero_grad(set_to_none=True)
                for j in range(2):
                    a,b=(0,3584) if rank%2==0 else (3584,4096)
                    denom=4096 if key=='fixed_global' else 2*(b-a)
                    with net.no_sync() if j==0 else nullcontext():
                        err=net(xs[i%4,j,a:b])-targets[i%4,j,a:b]
                        (err.square().sum()/(denom*1024)).backward()
                opt.step()
                if i+1 in (1,2,4,8,16):
                    weights=torch.cat([p.detach().flatten() for p in net.parameters()])
                    check=weights.clone()
                    dist.broadcast(check,0)
                    if not torch.equal(check,weights) or not weights.isfinite().all().item():
                        raise ValueError('replica mismatch')
                    grad=torch.cat([p.grad.detach().flatten() for p in net.parameters()])
                    states[i+1]=(weights-origin,grad)
            return states

        cache={}
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for lr,bias,key in groups:
                cache[lr,bias,key]=collect(key,bias,lr)
                if not all((lr,bias,c) in cache for c in ('fixed_global','fixed_local')):
                    continue
                reference=cache.pop((lr,bias,'fixed_global'))
                candidate=cache.pop((lr,bias,'fixed_local'))
                for k in reference:
                    for name,ref,cur in zip(('update','grad'),reference[k],candidate[k]):
                        x=ref.double()
                        y=cur.double()
                        a,b,d=x.norm(),y.norm(),(y-x).norm()
                        row=dict(rank=rank,world=dist.get_world_size(),seed=seed,trial=trial,
                                 lr=lr,bias=bias,step=k,metric=name,ref=a.item(),actual=b.item(),
                                 distance=d.item(),cos=(x.dot(y)/(a*b)).item())
                        print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
