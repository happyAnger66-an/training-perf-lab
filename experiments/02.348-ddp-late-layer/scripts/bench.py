"""Measure each bucket from local readiness to asynchronous reduction callback."""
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





DELAYS=['clean','first','second','last']
SYNC=['ddp']
REPEATS=11


def hook(state,bucket):
    tensor=bucket.buffer()
    ready=torch.cuda.Event(enable_timing=True)
    end=torch.cuda.Event(enable_timing=True)
    ready.record()
    state.append((bucket.index(),tensor.numel()*tensor.element_size(),ready,end))
    tensor.div_(dist.get_world_size())
    future=dist.all_reduce(tensor,async_op=True).get_future()

    def finish(f):
        result=f.value()[0]
        end.record()
        return result

    return future.then(finish)


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=348 if trial=='A' else 1348
        torch.manual_seed(seed)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)

        entries=[]
        net.register_comm_hook(entries,hook)

        def pause(grad):
            a=time.perf_counter_ns()
            time.sleep(0.012)
            paused.append((time.perf_counter_ns()-a)/1000)
            return grad

        paused=[]
        layers={'first':9,'second':2,'last':0}

        def step(sync,delay):
            paused.clear()
            handle=None
            if rank==0 and delay in layers:
                handle=net.module.layers[layers[delay]].weight.register_hook(pause)
            entries.clear()
            start=torch.cuda.Event(enable_timing=True)
            end=torch.cuda.Event(enable_timing=True)
            net.zero_grad(set_to_none=True)
            dist.barrier()
            torch.cuda.synchronize()
            a=time.perf_counter_ns()
            b=time.perf_counter_ns()
            start.record()
            loss=(net(x)-y).square().mean()
            loss.backward()
            end.record()
            c=time.perf_counter_ns()
            torch.cuda.synchronize()
            wall=(time.perf_counter_ns()-a)/1000
            buckets=[[idx,size,start.elapsed_time(x)*1000,start.elapsed_time(y)*1000]
                     for idx,size,x,y in entries]
            if handle is not None:
                handle.remove()
                if len(paused)!=1:
                    raise ValueError('missing delay')
            return dict(sync=sync,delay=delay,wait=sum(paused),total=wall,host=(c-b)/1000,
                        device=start.elapsed_time(end)*1000,buckets=buckets,loss=loss.item())

        for _ in range(8):
            step('ddp','clean')
        ref=torch.cat([p.grad.flatten() for p in net.parameters()])
        if not ref.isfinite().all().item() or not ref.norm().item():
            raise ValueError('invalid reference')
        rng=random.Random(seed)
        cases=[(s,d) for s in SYNC for d in DELAYS]
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for i in range(REPEATS):
                rng.shuffle(cases)
                for pos,(s,d) in enumerate(cases):
                    r=step(s,d)
                    actual=torch.cat([p.grad.flatten() for p in net.parameters()])
                    r.update(rank=rank,trial=trial,world=dist.get_world_size(),seed=seed,
                             rep=i,pos=pos,rel=((actual-ref).norm()/ref.norm()).item())
                    print(json.dumps(r),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
