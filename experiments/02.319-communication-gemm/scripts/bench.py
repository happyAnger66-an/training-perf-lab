"""Compare paired compute, communication, serialized and async windows."""
import json
import os
from pathlib import Path
import random
import sys
import time
from datetime import timedelta

import torch
import torch.distributed as dist

OPS = ("mm", "ar", "serial", "async")
CASES = [(1, 4), (1, 32), (1, 64), (1, 128), (1, 256), (2, 64), (4, 64), (4, 256)]
BATCH = 6
ROUNDS = 9


def sweep(dest, trial):
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda",local), timeout=timedelta(seconds=90))
    try:
        rank, world = dist.get_rank(), dist.get_world_size()
        seed = 39 if trial == "A" else 139
        gen = random.Random(seed)
        torch.manual_seed(seed + rank)
        dim = 4096
        opts = dict(device="cuda",dtype=torch.bfloat16)
        a = torch.randint(-1,2,(dim,dim),device="cuda").bfloat16()
        b = torch.randint(-1,2,(dim,dim),device="cuda").bfloat16()
        reference = a @ b
        cpu = (a[:12].cpu().float() @ b[:,:12].cpu().float()).bfloat16()
        if not torch.equal(reference[:12,:12].cpu(),cpu):
            raise ValueError("GEMM reference")
        c = torch.empty_like(reference)
        if local == 0:
            (dest/f'sdk-{rank}.txt').write_text(f'{torch.__version__} {torch.version.cuda}\n')
        with (dest/f"rank-{rank:02}.jsonl").open("x") as f:
            for repeat, mib in CASES if trial=="A" else reversed(CASES):
                # Disjoint slices avoid accumulation and overflow across iterations.
                gradient = torch.empty((BATCH, mib*524288), **opts)
                slices = gradient.unbind()
                for rnd in range(-2, ROUNDS):
                    order = list(OPS)
                    gen.shuffle(order)
                    for idx,mode in enumerate(order):
                        gradient.fill_(rank+1)
                        c.fill_(float('nan'))
                        torch.cuda.synchronize()
                        dist.barrier()
                        torch.cuda.synchronize()
                        start = time.perf_counter_ns()
                        for x in slices:
                            if mode != "mm":
                                work = dist.all_reduce(x,async_op=True)
                                if mode != "async":
                                    work.wait()
                            if mode != "ar":
                                for _ in range(repeat):
                                    torch.mm(a,b,out=c)
                            if mode=="async":
                                work.wait()
                        torch.cuda.synchronize()
                        us = (time.perf_counter_ns()-start)/1000/BATCH
                        if mode!="ar" and not torch.equal(c,reference):
                            raise ValueError("GEMM changed")
                        if mode!="mm" and not (gradient == world*(world+1)//2).all().item():
                            raise ValueError("gradient changed")
                        if rnd>=0:
                            row=dict(rank=rank,world=world,trial=trial,repeat=repeat,mib=mib,
                                     round=rnd,order=idx,mode=mode,batch=BATCH,us=us)
                            print(json.dumps(row),file=f,flush=True)
                del gradient,slices,x
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    sweep(Path(sys.argv[1]),sys.argv[2])
