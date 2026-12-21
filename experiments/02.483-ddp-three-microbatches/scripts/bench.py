"""Permutation controls with three fixed unequal microbatches."""
from contextlib import nullcontext
from itertools import permutations
from datetime import timedelta
from pathlib import Path
from runpy import run_path
import json
import math
import os
import random
import sys
import time
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

BASE=run_path(str(Path(__file__).resolve().parents[2]/'02.468-ddp-bucket-pipeline/scripts/bench.py'))
Network,OBJ=BASE['Network'],BASE['OBJ']
ORDERS=[''.join(seq) for seq in permutations('123')]
GROUPS={'b25':25,**{f'b{v}_{seq}':v for v in (48,64) for seq in ORDERS}}
ROWS=(8192,)


def spans(m,g):
    pieces={'1':(0,m//8),'2':(m//8,3*m//8),'3':(3*m//8,m)}
    seq='123' if g=='b25' else g.split('_')[1]
    return [pieces[i] for i in seq]


def run(number=483,groups=GROUPS,rows=ROWS,steps=12,repeats=7,factory=None):
    out,trial=Path(sys.argv[1]),sys.argv[2]
    width=1024
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=number if trial=='A' else 1000+number
        models={}
        for g,cap in groups.items():
            torch.manual_seed(seed)
            net=DDP(Network(),device_ids=[local],bucket_cap_mb=cap,gradient_as_bucket_view=True)
            opt=torch.optim.SGD(net.parameters(),lr=.1,foreach=False)
            hook=factory(net,g,steps) if factory else None
            models[g]=(net,opt,hook)
        net,opt,hook=models['b25']
        torch.manual_seed(seed+100+rank)
        xs=torch.randn(4,max(rows),width,device='cuda').bfloat16()
        ys=torch.randn(4,max(rows),width,device='cuda')
        initial=[p.detach().clone() for p in net.parameters()]
        origin=torch.cat([p.flatten() for p in initial])
        zero=torch.cuda.Event(enable_timing=True)
        def events():
            result=[torch.cuda.Event(enable_timing=True) for _ in range(steps)]
            for e in result:
                e.record()
            return result
        zero.record()
        fwd,bwd=events(),events()

        def step(i,m,timed=False):
            opt.zero_grad(set_to_none=True)
            net.module.selected=()
            for j,(a,b) in enumerate(spans(m,g)):
                final=j==2
                with nullcontext() if final else net.no_sync():
                    x,y=xs[i%4,a:b],ys[i%4,a:b]
                    loss=OBJ['objective']('manual',net(x),y)/(m*width)
                    if hook and final:
                        hook.index=i
                    if timed and factory and final:
                        fwd[i].record()
                    loss.backward()
                    if timed and factory and final:
                        bwd[i].record()
            opt.step()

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

        layouts={}
        for g,(net,opt,hook) in models.items():
            for m in rows:
                reset()
                for i in range(8):
                    step(i,m)
            layouts[g]=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
        net,opt,hook=models['b25']
        g='b25'
        refs={}
        for m in rows:
            reset()
            for i in range(steps):
                step(i,m)
            refs[m]=verify()
            if not refs[m].norm().item():
                raise ValueError('empty update')
        order=[(m,g) for m in rows for g in groups]
        if trial=='B':
            order.reverse()
        rng=random.Random(seed)
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(repeats):
                rng.shuffle(order)
                for pos,(m,g) in enumerate(order):
                    net,opt,hook=models[g]
                    reset()
                    if hook:
                        hook.begin(zero)
                    torch.cuda.synchronize()
                    dist.barrier()
                    torch.cuda.synchronize()
                    start=time.perf_counter_ns()
                    if factory:
                        zero.record()
                    for i in range(steps):
                        step(i,m,True)
                    torch.cuda.synchronize()
                    elapsed=(time.perf_counter_ns()-start)/1000
                    trace={}
                    if factory:
                        trace['gpu']={k:[round(1000*zero.elapsed_time(e),3) for e in ev]
                                      for k,ev in [('forward',fwd),('backward',bwd)]}
                    if hook:
                        trace['communication']=hook.end()
                    u=verify()
                    rel=((u-refs[m]).norm()/refs[m].norm()).item()
                    if not math.isfinite(rel) or rel>=.0001:
                        raise ValueError('invalid relative error')
                    del u
                    row=dict(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,steps=steps,
                             rep=rep,pos=pos,case=g,cap=groups[g],rows=m,buckets=layouts[g],rel=rel,
                             width=width,total=elapsed,trace=trace,spans=spans(m,g))
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run()
