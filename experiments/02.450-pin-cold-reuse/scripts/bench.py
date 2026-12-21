"""Allocation, CPU fill and H2D costs for new, cached and retained buffers."""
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
SIZES=(4,16,64,128)
clock=time.perf_counter_ns


def snap():
    stats=torch.cuda.memory.host_memory_stats()
    return [int(stats[k+'.current']) for k in ('active_bytes','allocated_bytes')]


def run(out,trial):
    local=int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl',device_id=torch.device('cuda',local),timeout=timedelta(seconds=90))
    rank=dist.get_rank()
    try:
        if not local:
            (out/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        stream=torch.cuda.Stream()
        dst=torch.empty(128*M,dtype=torch.uint8,device='cuda')
        def pin(size):
            return torch.empty(size,dtype=torch.uint8,pin_memory=True)
        def probe():
            z=pin(512)
            del z
        warm=pin(M).fill_(113)
        dst[:M].copy_(warm,non_blocking=True)
        assert (dst[:M]==113).all().item()
        del warm
        probe()
        sizes=SIZES if trial=='A' else SIZES[::-1]
        with (out/f'rank-{rank:02}.jsonl').open('x') as f:
            for mib in sizes:
                n=mib*M
                target=dst[:n]
                for j in range(15):
                    pattern=1+j+mib
                    mode='cold' if not j else 'keep' if j%2 else 'again'
                    probe()
                    before=snap()
                    dist.barrier()
                    torch.cuda.synchronize()
                    t0=clock()
                    if mode!='keep':
                        x=pin(n)
                    t1=clock()
                    x.fill_(pattern)
                    t2=clock()
                    with torch.cuda.stream(stream):
                        target.copy_(x,non_blocking=True)
                    stream.synchronize()
                    t3=clock()
                    current=snap()
                    if not (target==pattern).all().item():
                        raise ValueError('H2D mismatch')
                    if mode=='keep' or j==14:
                        del x
                    print(json.dumps(dict(rank=rank,world=dist.get_world_size(),trial=trial,j=j,mib=mib,
                                          mode=mode,before=before,current=current,alloc=t1-t0,fill=t2-t1,
                                          dma=t3-t2,elapsed=t3-t0,checked=True)),file=f,flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    run(Path(sys.argv[1]),sys.argv[2])
