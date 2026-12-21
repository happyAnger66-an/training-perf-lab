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

from contextlib import nullcontext
from torch.utils.checkpoint import checkpoint
from torch import nn

STEPS=1
REPEATS=5
HISTORY=run_path(str(Path(__file__).resolve().parents[2]/'02.390-ddp-allocator-history/scripts/bench.py'))
CASES=HISTORY['CASES']


class Meter(Network):
    mode='native'

    def __init__(self,width):
        nn.Module.__init__(self)
        self.layers=nn.ModuleList(nn.Linear(width,width,bias=False,device="cuda") for _ in range(16))
        self.width=width

    def mark(self,name):
        torch.cuda.synchronize()
        self.requests[name]=torch.cuda.memory_stats().get('requested_bytes.all.peak',0)
        super().mark(name)

    def pack(self,tensor):
        if tuple(tensor.shape)==(self.width,self.width) and tensor.dtype==torch.bfloat16:
            self.saved+=1
        return tensor.detach()

    def forward(self,x):
        if self.mode=='native':
            return super().forward(x)

        def part(x,start):
            for i in range(start,start+4):
                before=torch.cuda.memory_stats()
                w=self.layers[i].weight.bfloat16()
                after=torch.cuda.memory_stats()
                self.alloc.append([i]+[after.get(key,0)-before.get(key,0)
                                       for key in ('allocated_bytes.all.current','requested_bytes.all.current')])
                linear=torch.nn.functional.linear(x,w)
                del w
                old=torch.cuda.memory_allocated()
                relu=linear.relu()
                self.alloc[-1].append(torch.cuda.memory_allocated()-old)
                del linear
                scale=relu*0.125
                del relu
                old=torch.cuda.memory_allocated()
                out=x+scale
                self.alloc[-1].append(torch.cuda.memory_allocated()-old)
                del scale
                x=out
                del out
            return x

        for j in range(0,16,4):
            if j in self.selected:
                x=checkpoint(part,x,j,use_reentrant=False,preserve_rng_state=False)
            else:
                x=part(x,j)
            self.watch(x,'cast' if j==12 else 'block'+str(j//4+2))
        return self.watch(x.float(),'loss')


def run(out,trial,number=399,cases=CASES,steps=STEPS,repeats=REPEATS,trace=True,
        heavy=6400,width=1280,policy=HISTORY["prime"]):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number if trial=='A' else 1000+number
        torch.manual_seed(seed)
        net=DDP(Meter(width),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)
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
            net.module.alloc=[]
            net.module.requests={}
            net.module.saved=0
            net.module.mode=path if monitor else 'native'
            with torch.autograd.graph.saved_tensors_hooks(net.module.pack,lambda t:t) if path=='saved' else nullcontext():
                pred=net(x)
                before=torch.cuda.memory_stats()
                diff=pred-y
                after=torch.cuda.memory_stats()
                net.module.diff=[after[key]-before[key] for key in ('allocated_bytes.all.current','requested_bytes.all.current')]
                del pred
                loss=diff.square().sum()/(4096*width)
                del diff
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
                    if policy:
                        policy(case,width)
                    reqbase=torch.cuda.memory_stats().get('requested_bytes.all.current',0)-6*n*width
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
                             base=base,peak=peak,diff=net.module.diff,reqbase=reqbase,requested=net.module.requests,
                             alloc=net.module.alloc,saved=net.module.saved,phases=phases,total=elapsed)
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
