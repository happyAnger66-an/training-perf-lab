"""Vary effective counts per update and compare denominator reduction paths."""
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
CASES=['oracle','device','loop','foreach','async','item']


def size(i,rank):
    return 512+128*((i*3+rank*5)%9)


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=374 if trial=='A' else 1374
        torch.manual_seed(seed)
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
        torch.manual_seed(seed+100+rank)
        xs=torch.randn(8,2048,1024,device='cuda').bfloat16()
        ys=torch.randn(8,2048,1024,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])
        case='oracle'
        sizes_local=[size(i,rank) for i in range(STEPS)]
        source=torch.tensor(sizes_local,dtype=torch.int64,device='cuda')
        expected=torch.tensor([sum(size(i,r) for r in range(16)) for i in range(STEPS)],
                              dtype=torch.int64,device='cuda')
        counts=source.clone()

        norms=torch.empty(STEPS,device='cuda')

        def step(i):
            opt.zero_grad(set_to_none=True)
            handle=None
            if case=='async':
                handle=dist.all_reduce(counts[i:i+1],async_op=True)
            elif case!='oracle':
                dist.all_reduce(counts[i:i+1])
            count=counts[i]
            pred=net(xs[i%8])
            n=sizes_local[i]
            numerator=(pred[:n]-ys[i%8,:n]).square().sum()
            if case in ('oracle','device'):
                (numerator/(count*64)).backward()
            else:
                numerator.backward()
                if handle is not None:
                    handle.wait()
                factor=1./((count.item() if case=='item' else count)*64)
                grads=[p.grad for p in net.parameters()]
                if case=='loop':
                    for g in grads:
                        g.mul_(factor)
                else:
                    torch._foreach_mul_(grads,factor)
            norms[i]=torch.nn.utils.clip_grad_norm_(net.parameters(),.03)
            opt.step()

        @torch.no_grad()
        def reset():
            counts.copy_(expected if case=='oracle' else source)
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

        reset()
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
                    if not torch.equal(counts,expected):
                        raise ValueError('incorrect global denominator')
                    layout=counts.tolist()
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=STEPS,
                             rep=rep,pos=pos,mode=mode,case=case,buckets=sizes,rel=rel,norms=norms.tolist(),counts=layout,local=sizes_local,
                             host=(host-start)/1000,tail=(end-host)/1000,total=(end-start)/1000)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
