"""Compare globally empty updates, zero gradients and skip semantics."""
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

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']

CASES=['oracle','skip','zero','none']
STEPS=8


def size(i,r):
    if i in (2,5):
        return 0
    if (r+i)%4==0:
        return 0
    return 128+32*((r*7+i)%12)


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=372 if trial=='A' else 1372
        torch.manual_seed(seed)
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        torch.manual_seed(seed+100+rank)
        xs=torch.randn(8,512,1024,device='cuda').bfloat16()
        ys=torch.randn(8,512,1024,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])

        def vector(opt):
            parts=[torch.cat([p.detach().flatten() for p in net.parameters()])-origin]
            for k in ('exp_avg','exp_avg_sq'):
                parts.append(torch.cat([opt.state[p][k].flatten() for p in net.parameters()]))
            return parts

        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for decay in ([0.,0.1] if trial=='A' else [0.1,0.]):
                for case in ['oracle']+(CASES[1:] if trial=='A' else CASES[:0:-1]):
                    with torch.no_grad():
                        for p,v in zip(net.parameters(),initial):
                            p.copy_(v)
                    opt=torch.optim.AdamW(net.parameters(),lr=.0003,weight_decay=decay,foreach=False)
                    prev=None
                    for i in range(STEPS):
                        opt.zero_grad(set_to_none=True)
                        n=size(i,rank)
                        expected=sum(size(i,r) for r in range(16))
                        count=expected
                        if case!='oracle':
                            cnt=torch.tensor(n,device='cuda',dtype=torch.int64)
                            dist.all_reduce(cnt)
                            count=cnt.item()
                        if count!=expected:
                            raise ValueError('wrong global count')
                        if count or case=='zero':
                            pred=net(xs[i])
                            loss=(pred[:n]-ys[i,:n]).square().sum()/(max(1,count)*64)
                            loss.backward()
                            if not count and any(torch.count_nonzero(p.grad).item() for p in net.parameters()):
                                raise ValueError('expected zero gradients')
                            opt.step()
                        elif case=='none':
                            opt.step()
                        actual=vector(opt)
                        steps={int(opt.state[p]['step'].item()) for p in net.parameters()}
                        if len(steps)!=1:
                            raise ValueError('inconsistent optimizer clock')
                        if case=='oracle':
                            if i==0:
                                refs=[]
                            refs.append(actual)
                        relative=[]
                        for v,ref in zip(actual,refs[i]):
                            check=v.clone()
                            dist.broadcast(check,src=0)
                            if not torch.equal(check,v) or not v.isfinite().all().item():
                                raise ValueError('replica mismatch')
                            relative.append(((v-ref).norm()/ref.norm()).item())
                        motion=(actual[0]-prev).norm().item() if prev is not None else actual[0].norm().item()
                        prev=actual[0]
                        row=dict(rank=rank,trial=trial,seed=seed,world=dist.get_world_size(),decay=decay,
                                 case=case,i=i,n=n,count=count,steps=steps.pop(),motion=motion,rel=relative)
                        print(json.dumps(row),file=f,flush=True)
                    del opt
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
