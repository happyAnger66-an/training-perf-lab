"""Device-only intervals in native DDP with a delayed rank."""
from datetime import timedelta
import time
from tempfile import TemporaryDirectory
import json
import os
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

MLP=run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))['ResidualMLP']





DELAYS=['clean','single']
SYNC=['ddp']
REPEATS=7


def extract(prof):
    with TemporaryDirectory() as d:
        path=Path(d)/'trace.json'
        prof.export_chrome_trace(str(path))
        events=json.loads(path.read_text())['traceEvents']
    kernels=sorted([e for e in events if e.get('cat')=='kernel' and e['dur']>0],key=lambda e:e['ts'])
    result=[]
    for e in kernels:
        name=e['name'].lower().replace('_','')
        label='ar' if 'allreduce' in name else 'other'
        result.append([label,round(e['ts']-kernels[0]['ts'],4),round(e['dur'],4)])
    return result


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=349 if trial=='A' else 1349
        torch.manual_seed(seed)
        x=torch.randn(2048,1024,device='cuda').bfloat16()
        y=torch.randn(2048,1024,device='cuda')
        net=DDP(MLP(),device_ids=[local],bucket_cap_mb=25,gradient_as_bucket_view=True)

        def step(sync,delay):
            net.zero_grad(set_to_none=True)
            dist.barrier()
            torch.cuda.synchronize()
            a=time.perf_counter_ns()
            if delay=='all' or (delay=='single' and rank==0):
                time.sleep(0.012)
            b=time.perf_counter_ns()
            loss=(net(x)-y).square().mean()
            loss.backward()
            c=time.perf_counter_ns()
            torch.cuda.synchronize()
            end=time.perf_counter_ns()
            return dict(sync=sync,delay=delay,wait=(b-a)/1000,host=(c-b)/1000,
                        drain=(end-c)/1000,total=(end-a)/1000,loss=loss.item())

        for _ in range(8):
            step('ddp','clean')
        ref=torch.cat([p.grad.flatten() for p in net.parameters()])
        if not ref.isfinite().all().item() or not ref.norm().item():
            raise ValueError('invalid reference')
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for d in DELAYS if trial=='A' else DELAYS[::-1]:
                raw=[step('ddp',d) for _ in range(REPEATS)]
                with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                                       torch.profiler.ProfilerActivity.CUDA]) as prof:
                    traced=step('ddp',d)
                actual=torch.cat([p.grad.flatten() for p in net.parameters()])
                sizes=[int(v) for v in net._get_ddp_logging_data()['rebuilt_bucket_sizes'].split(',')]
                r=dict(rank=rank,trial=trial,world=dist.get_world_size(),seed=seed,delay=d,
                       ref=raw,trace=traced,buckets=sizes,kernels=extract(prof),
                       rel=((actual-ref).norm()/ref.norm()).item())
                print(json.dumps(r),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
