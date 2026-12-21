"""Train on exactly the same rows with different work distributions."""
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

STEPS=32
REPEATS=7
MODES=['continuous']
CASES=['clean','fixed1024','rotate1024','pad1024','fixed1536','rotate1536','pad1536']


def partition(case,i,rank):
    extra=0 if case=='clean' else int(case[-4:])
    split=2048+(-extra if case.startswith('rotate') and i%2 else extra)
    a,b=(0,split) if rank%2==0 else (split,4096)
    return a,b,2048+extra if case.startswith('pad') else b-a


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=361 if trial=='A' else 1361
        torch.manual_seed(seed)
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
        torch.manual_seed(seed+100+rank//2)
        xs=torch.randn(8,4096,1024,device='cuda').bfloat16()
        ys=torch.randn(8,4096,1024,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])
        case='clean'
        # Build all contiguous input views and padded tensors outside timing.
        data={}
        for key in CASES:
            data[key]=[]
            for i in range(8):
                a,b,n=partition(key,i,rank)
                x,y=xs[i,a:b],ys[i,a:b]
                if b-a<n:
                    x=torch.nn.functional.pad(x,(0,0,0,n-(b-a)))
                    y=torch.nn.functional.pad(y,(0,0,0,n-(b-a)))
                data[key].append((x,y,b-a))

        def step(i):
            opt.zero_grad(set_to_none=True)
            x,y,valid=data[case][i%8]
            pred=net(x)
            loss=(pred[:valid]-y[:valid]).square().sum()/(2048*1024)
            loss.backward()
            opt.step()

        @torch.no_grad()
        def reset():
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
            step(i)
        sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
        reset()
        for i in range(STEPS):
            step(i)
        ref=verify()
        if not ref.norm().item():
            raise ValueError('empty update')
        rng=random.Random(seed)
        cases=[(m,c) for m in MODES for c in CASES]
        if trial=='B':
            cases.reverse()
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(REPEATS):
                rng.shuffle(cases)
                for pos,(mode,case) in enumerate(cases):
                    reset()
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    start=time.perf_counter_ns()
                    for i in range(STEPS):
                        step(i)
                        if mode=='drain':
                            torch.cuda.synchronize()
                    host=time.perf_counter_ns()
                    torch.cuda.synchronize()
                    end=time.perf_counter_ns()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not math.isfinite(rel):
                        raise ValueError('invalid relative error')
                    layout=[partition(case,i,rank) for i in range(8)]
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=STEPS,
                             rep=rep,pos=pos,mode=mode,case=case,buckets=sizes,rel=rel,layout=layout,waits=[],
                             host=(host-start)/1000,tail=(end-host)/1000,total=(end-start)/1000)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
