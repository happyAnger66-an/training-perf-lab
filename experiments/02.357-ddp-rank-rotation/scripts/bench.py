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
MODES=['continuous']
CASES=['clean']+['before'+kind+str(ms) for ms in [4,8] for kind in ('fixed','pair','cross','rotate','aligned')]


def schedule(case,i,rank):
    if case=='clean':
        return 0
    kind=case[6:-1]
    selected={'fixed':rank==0,'pair':rank==i%2,'cross':rank==8*(i%2),
              'rotate':rank==i%16,'aligned':i%16==8}
    return int(case[-1])*1000 if selected[kind] else 0


def run(out,trial,number=357,modes=MODES,conditions=CASES,inject=schedule,limits=None,steps=STEPS):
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
            dose=inject(case,i,rank)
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
        for i in range(steps):
            step(i)
        ref=verify()
        if not ref.norm().item():
            raise ValueError('empty update')
        rng=random.Random(seed)
        cases=[(m,c) for m in modes for c in conditions]
        marks=[]
        if limits:
            marks=[torch.cuda.Event(enable_timing=True) for _ in range(steps+1)]
            for mark in marks:
                mark.record()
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
                    if marks:
                        marks[0].record()
                        limit=limits[mode]
                    for i in range(steps):
                        if marks and limit and i>=limit:
                            marks[i-limit+1].synchronize()
                        step(i)
                        if marks:
                            marks[i+1].record()
                        if mode=='drain':
                            torch.cuda.synchronize()
                    host=time.perf_counter_ns()
                    torch.cuda.synchronize()
                    end=time.perf_counter_ns()
                    u=verify()
                    rel=((u-ref).norm()/ref.norm()).item()
                    if not rel<.001:
                        raise ValueError('update mismatch')
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             rep=rep,pos=pos,mode=mode,case=case,buckets=sizes,rel=rel,waits=waits,
                             host=(host-start)/1000,tail=(end-host)/1000,total=(end-start)/1000)
                    if marks:
                        row['ticks']=[a.elapsed_time(b)*1000 for a,b in zip(marks,marks[1:])]
                    print(json.dumps(row),file=f,flush=True)
        handle.remove()
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
