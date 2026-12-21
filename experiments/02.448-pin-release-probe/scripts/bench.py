"""Separate Python reference release, stream synchronization and pinned counters."""
from datetime import timedelta
import json
import os
from pathlib import Path
import random
import sys
import time
import torch
import torch.distributed as dist

M=2**20
CASES=('unused','early','late','blocking')
PROBES=('stats','pageable','tiny','same')
clock=time.perf_counter_ns


def snap():
    stats=torch.cuda.memory.host_memory_stats()
    return [int(stats[k+'.current']) for k in ('active_bytes','allocated_bytes')]


def sample(dst,stream,mode,probe,pattern):
    torch.cuda.synchronize()
    def pin(n):
        return torch.empty(n,dtype=torch.uint8,pin_memory=True)
    # A fresh allocation gives prior completed events a chance to retire.
    z=pin(512)
    del z
    before=snap()
    n=dst.numel()
    x=pin(n).fill_(pattern)
    live=snap()
    with torch.cuda.stream(stream):
        if mode!='unused':
            dst.copy_(x,non_blocking=mode!='blocking')
    if mode=='late':
        stream.synchronize()
    del x
    released=snap()
    torch.cuda.synchronize()
    synced=snap()
    start=clock()
    if probe=='stats':
        snap()
    elif probe=='pageable':
        torch.empty(512,dtype=torch.uint8)
    else:
        z=pin(n if probe=='same' else 512)
        del z
    ns=clock()-start
    final=snap()
    if mode!='unused' and not (dst==pattern).all().item():
        raise ValueError('copy failed')
    return dict(before=before,live=live,released=released,synced=synced,final=final,ns=ns,
                checked=mode!='unused')


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if not local:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        stream=torch.cuda.Stream()
        dst=torch.empty(16*M,dtype=torch.uint8,device='cuda')
        order=[(m,q) for m in CASES for q in PROBES]
        rng=random.Random(448 if trial=='A' else 1448)
        for m in CASES:
            sample(dst,stream,m,'tiny',23)
        dist.barrier()
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for rep in range(7):
                rng.shuffle(order)
                for pos,(m,q) in enumerate(order):
                    rec=sample(dst,stream,m,q,1+rep*len(order)+pos)
                    print(json.dumps(dict(rank=rank,world=dist.get_world_size(),trial=trial,rep=rep,pos=pos,
                                          mode=m,probe=q,**rec)),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
