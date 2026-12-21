"""Isolate allocator rounding and reuse on the PPU runtime."""
from datetime import timedelta
from pathlib import Path
import json
import os
import random
import sys

import torch
import torch.distributed as dist


def measure(width,mode):
    src=torch.ones(width,width,device='cuda')
    torch.cuda.synchronize()
    torch.cuda.empty_cache()
    if mode=='reuse':
        cache=[torch.empty(5<<20,dtype=torch.uint8,device='cuda') for _ in range(15)]
        del cache
    keep=[]
    weights=[]
    sizes=[]
    for _ in range(15):
        if mode=='mixed':
            keep.append(torch.empty(6144,width,dtype=torch.bfloat16,device='cuda'))
        before=torch.cuda.memory_allocated()
        weights.append(src.bfloat16())
        sizes.append(torch.cuda.memory_allocated()-before)
    if any(not torch.all(w==1).item() for w in weights):
        raise ValueError('conversion error')
    return sizes


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if local==0:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        ready=torch.ones(1,device='cuda')
        dist.all_reduce(ready)
        if ready.item()!=16:
            raise ValueError('world')
        seed=388 if trial=='A' else 1388
        rng=random.Random(seed+rank)
        order=[(w,m) for w in (1024,1280,1536,1792,2048) for m in ('clean','reuse','mixed')]
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(3):
                rng.shuffle(order)
                for w,m in order:
                    row=dict(rank=rank,trial=trial,seed=seed,rep=rep,width=w,mode=m,allocated=measure(w,m))
                    print(json.dumps(row),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
