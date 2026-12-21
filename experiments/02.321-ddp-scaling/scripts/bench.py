"""Scaling with globally reproducible data and real DDP on both platforms."""
import hashlib
import json
import os
from datetime import timedelta
from pathlib import Path
from runpy import run_path
import sys

import torch
import torch.distributed as dist

model = run_path(str(Path(__file__).resolve().parents[2]/'02.320-ddp-buckets/scripts/bench.py'))
sample = model['sample']


def data(seed,total,world,rank):
    # All ranks consume shards of the same CPU sequence. No input transfer in timed steps.
    gen = torch.Generator().manual_seed(seed+10)
    width = model["WIDTH"]
    inputs = torch.randn(total,width,generator=gen).bfloat16()
    target = torch.randn(total,width,generator=gen)
    digest = hashlib.sha256()
    for value in (inputs,target):
        digest.update(value.view(torch.uint8).numpy().data)
    return inputs.chunk(world)[rank].cuda(), target.chunk(world)[rank].cuda(), digest.hexdigest()


def main(out,trial):
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=100))
    rank,world = dist.get_rank(),dist.get_world_size()
    try:
        if local==0:
            (out/f"sdk-{rank}.txt").write_text(f"{torch.__version__} {torch.version.cuda}\n")
        seed=51 if trial=="A" else 151
        totals=sorted({16384,world*2048}, reverse=(trial=="B"))
        with (out/f'rank-{rank:02}.jsonl').open("x") as f:
            for total in totals:
                x,target,sha = data(seed,total,world,rank)
                for cap in ((25,64) if trial=="A" else (64,25)):
                    result,weights=sample(x,target,local,seed,cap)
                    result.update(rank=rank,trial=trial,world=world,batch=total//world,total=total,
                                  sha=sha,seed=seed,norm=weights.norm().item())
                    print(json.dumps(result),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2])
