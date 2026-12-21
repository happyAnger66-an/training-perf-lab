"""Paired timing with deterministic input, training updates and controlled skew."""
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

STEPS=32
REPEATS=7
MODES=['continuous','drain']
CASES=['clean','before1','last1','before8','last8']


def schedule(case,i,rank):
    if case=='clean' or rank:
        return 0
    if case.endswith('1'):
        return 1000
    return 8000 if i%8==4 else 0


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=356 if trial=='A' else 1356
        torch.manual_seed(seed)
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
        opt=torch.optim.SGD(net.parameters(),lr=0.1,foreach=False)
        torch.manual_seed(seed+100+rank)
        xs=torch.randn(8,2048,1024,device='cuda').bfloat16()
        ys=torch.randn(8,2048,1024,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])
        dose=0
        case='clean'
        waits=[]

        def pause():
            a=time.perf_counter_ns()
            time.sleep(dose/1e6)
            waits.append((time.perf_counter_ns()-a)/1000)

        def gradient(grad):
            if case.startswith('last') and dose:
                pause()
            return grad

        handle=net.module.layers[0].weight.register_hook(gradient)

        def step(i):
            nonlocal dose
            dose=schedule(case,i,rank)
            opt.zero_grad(set_to_none=True)
            if case.startswith('before') and dose:
                pause()
            loss=(net(xs[i%8])-ys[i%8]).square().mean()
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
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(REPEATS):
                rng.shuffle(cases)
                for pos,(mode,case) in enumerate(cases):
                    reset()
                    waits.clear()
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
                    if not rel<.001:
                        raise ValueError('update mismatch')
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=STEPS,
                             rep=rep,pos=pos,mode=mode,case=case,buckets=sizes,rel=rel,waits=waits,
                             host=(host-start)/1000,tail=(end-host)/1000,total=(end-start)/1000)
                    print(json.dumps(row),file=f,flush=True)
        handle.remove()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
