"""Independent per-device AdamW updates. Keep only anonymized kernel intervals."""
from datetime import timedelta
import json
import os
from pathlib import Path
import sys
import time
from tempfile import TemporaryDirectory

import torch
import torch.distributed as dist


def intervals(prof):
    with TemporaryDirectory() as folder:
        path=Path(folder)/'trace.json'
        prof.export_chrome_trace(str(path))
        events=json.loads(path.read_text())['traceEvents']
    kernels=sorted((e['ts'],e['dur']) for e in events if e.get('cat')=='kernel' and e['dur']>0)
    if not kernels:
        raise ValueError("no device events")
    zero=kernels[0][0]
    return [[round(t-zero,4),round(t-zero+d,4)] for t,d in kernels]


def sample(count,mode,seed):
    torch.manual_seed(seed)
    params=[torch.nn.Parameter(torch.randn(1024,1024,device='cuda')*0.02) for _ in range(count)]
    for p in params:
        p.grad=torch.randn_like(p)*1e-4
    initial=torch.stack([p.detach() for p in params]).cpu()
    opt=torch.optim.AdamW(params,lr=1e-4,foreach=mode=='foreach',fused=mode=='fused')

    def window(steps):
        start=time.perf_counter_ns()
        for _ in range(steps):
            opt.step()
        torch.cuda.synchronize()
        return (time.perf_counter_ns()-start)/1000/steps

    window(8)
    before=torch.cuda.memory_allocated()
    times=[]
    for _ in range(7):
        dist.barrier()
        torch.cuda.synchronize()
        torch.cuda.reset_peak_memory_stats()
        times.append(window(20))
    extra=torch.cuda.max_memory_allocated()-before
    if any(s['step'].item()!=148 for s in opt.state.values()):
        raise ValueError('step mismatch')
    update=torch.stack([p.detach() for p in params]).cpu()-initial
    dist.barrier()
    torch.cuda.synchronize()
    with torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,
                                           torch.profiler.ProfilerActivity.CUDA]) as prof:
        trace_us=window(4)
    return dict(count=count,mode=mode,us=times,trace_us=trace_us,extra=extra,
                kernels=intervals(prof)),update


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        seed=(331 if trial=='A' else 1331)+rank
        modes=['loop','foreach','fused']
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for count in ((1,2,16) if trial=='A' else (16,2,1)):
                results={m:sample(count,m,seed) for m in (modes if trial=='A' else modes[::-1])}
                ref=results['loop'][1]
                for row,u in results.values():
                    row.update(rank=rank,world=dist.get_world_size(),trial=trial,seed=seed,
                               rel=((u-ref).norm()/ref.norm()).item())
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
