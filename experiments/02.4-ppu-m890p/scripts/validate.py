"""Held-out 2 MiB case. Same batch timing as collective.py, including stream ordering."""

import json
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dist.init_process_group(
    "nccl", timeout=timedelta(seconds=100), device_id=torch.device("cuda", local)
)
world = dist.get_world_size()
rank = dist.get_rank()
trial = os.getenv("VALIDATION_TRIAL", "check")
assert trial in ("check", "repeat")
torch.manual_seed(42)
opts = dict(device="cuda", dtype=torch.bfloat16)
a = torch.randn(256, 4096, **opts)
b = torch.randn(4096, 4096, **opts)
out = torch.empty(256, 4096, **opts)


def compute():
    torch.mm(a, b, out=out)


def reduce():
    dist.all_reduce(out)


def serial():
    compute()
    reduce()


def measure(fn):
    for _ in range(16):
        fn()
    samples = []
    for _ in range(15):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        t = time.perf_counter()
        for _ in range(16):
            fn()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t) * 1e6 / 16)
    return samples


try:
    # Same inputs on all ranks. BF16 sum can round differently across algorithms.
    compute()
    ref = out.clone().float()
    serial()
    torch.testing.assert_close(out.float() / world, ref, rtol=0.06, atol=0.1)
    with open(f"data/{trial}-{world}-{rank:02}.jsonl", "x") as f:
        for op in (compute, reduce, serial):
            out.zero_()
            samples = measure(op)
            print(
                json.dumps(dict(rank=rank, case=op.__name__, us=samples)),
                file=f,
                flush=True,
            )
        torch.testing.assert_close(out.float() / world, ref, rtol=0.06, atol=0.1)
finally:
    dist.destroy_process_group()
# Allow all torchrun agents to reach their exit barrier before the store closes.
if trial == "repeat" and rank == 0:
    time.sleep(3)
