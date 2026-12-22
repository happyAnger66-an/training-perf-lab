"""Measure isolated equal-split AllToAll. Use round-trip checks outside timing."""
import json
import os
from pathlib import Path
import sys
import time
from datetime import timedelta
import torch
import torch.distributed as dist


def read_ports():
    result = []
    for i in range(8):
        p = Path(f'/sys/class/infiniband/mlx5_{i}/ports/1/counters')
        result.append([int((p / name).read_text()) for name in ('port_xmit_data','port_rcv_data')])
    return result


def main(out):
    local = int(os.environ['LOCAL_RANK'])
    torch.cuda.set_device(local)
    dist.init_process_group('nccl', device_id=torch.device('cuda',local),
                            timeout=timedelta(seconds=100))
    try:
        world, rank = dist.get_world_size(), dist.get_rank()
        assert world==16 and rank==int(os.environ['GROUP_RANK'])*8+local
        torch.manual_seed(rank+7)
        a = torch.randint(0,128,(world,2**23),device='cuda',dtype=torch.bfloat16)
        a[:,0] = torch.arange(world,device='cuda')+rank*16
        b = torch.empty_like(a)
        check = torch.empty_like(a)
        for _ in range(10):
            dist.all_to_all_single(b,a)
        for window in range(3):
            steps = 128
            start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
            dist.barrier()
            torch.cuda.synchronize()
            time.sleep(0.25)
            prior = read_ports() if local==0 else None
            dist.barrier()
            torch.cuda.synchronize()
            t0 = time.perf_counter()
            start.record()
            for _ in range(steps):
                dist.all_to_all_single(b,a)
            end.record()
            torch.cuda.synchronize()
            elapsed = time.perf_counter()-t0
            dist.barrier()
            torch.cuda.synchronize()
            time.sleep(0.25)
            post = read_ports() if local==0 else None
            assert torch.equal(b[:,0],torch.arange(world,device='cuda')*16+rank)
            dist.all_to_all_single(check,b)
            assert torch.equal(a,check)
            row = dict(rank=rank,window=window,steps=steps,nbytes=a.nbytes,wall_s=elapsed,
                       event_ms=start.elapsed_time(end),pre=prior,post=post,verified=True)
            with (out/f'rank-{rank:02}.jsonl').open('a') as f:
                print(json.dumps(row),file=f)
    finally:
        dist.destroy_process_group()


if __name__=='__main__':
    main(Path(sys.argv[1]))
