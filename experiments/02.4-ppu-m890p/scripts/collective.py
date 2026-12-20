"""PCCL via PyTorch NCCL compatibility. Per-rank payload, blocking wall time."""

import json
import os
import time
from datetime import timedelta

import torch
import torch.distributed as dist

local = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(local)
dist.init_process_group("nccl", timeout=timedelta(seconds=100))
rank = dist.get_rank()
world = dist.get_world_size()
opts = dict(device="cuda", dtype=torch.bfloat16)


def sync():
    torch.cuda.synchronize()
    dist.barrier()
    torch.cuda.synchronize()


def screen(f):
    # Independent local work bracketed by global barriers. No communications timed here.
    torch.manual_seed(42)
    for case in ("copy", "gemm"):
        if case == "copy":
            a = torch.randn(512 * 2**19, **opts)
            b = torch.empty_like(a)
            work = a.numel() * 4

            def do():
                b.copy_(a)
        else:
            a = torch.randn(4096, 4096, **opts)
            b = torch.randn_like(a)
            c = torch.empty_like(a)
            work = 2 * 4096**3

            def do():
                torch.mm(a, b, out=c)

        for _ in range(32):
            do()
        sync()
        samples = []
        for _ in range(7):
            t = time.perf_counter()
            for _ in range(32):
                do()
            torch.cuda.synchronize()
            samples.append((time.perf_counter() - t) * 1e6 / 32)
        if case == "copy":
            assert torch.equal(a, b)
        else:
            assert torch.isfinite(c).all().item()
            # Check a sample of dot products independently on CPU.
            ref = a[:8].cpu().float() @ b[:, :8].cpu().float()
            torch.testing.assert_close(
                c[:8, :8].float().cpu(), ref, atol=0.6, rtol=0.015
            )
        print(
            json.dumps(dict(rank=rank, case=case, work=work, us=samples)),
            file=f,
            flush=True,
        )


def bench(case, mib, f):
    elements = int(mib * 2**19)
    # A unique source and destination value for validating each all-to-all chunk.
    if case == "all_reduce":
        a = torch.full((elements,), 1, **opts)

        def do():
            dist.all_reduce(a)

        do()
        assert torch.all(a == world).item()
        a.zero_()  # repeat without overflow
    elif case == "all_gather":
        a = torch.full((elements // world,), rank, **opts)
        b = torch.empty(elements, **opts)

        def do():
            dist.all_gather_into_tensor(b, a)

        do()
        expected = torch.arange(world, device="cuda").to(torch.bfloat16).view(-1, 1)
        assert torch.all(b.view(world, -1) == expected).item()
    else:
        a = torch.empty(elements, **opts)
        for j, chunk in enumerate(a.chunk(world)):
            chunk.fill_((rank + j * 3) % 127)
        b = torch.empty_like(a)

        def do():
            dist.all_to_all_single(b, a)

        do()
        expected = torch.tensor(
            [(j + 3 * rank) % 127 for j in range(world)], **opts
        ).view(-1, 1)
        assert torch.all(b.view(world, -1) == expected).item()
    for _ in range(10):
        do()
    batch = 16 if mib <= 4 else 4
    samples = []
    for _ in range(15):
        sync()
        t = time.perf_counter()
        for _ in range(batch):
            do()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - t) * 1e6 / batch)
    print(
        json.dumps(dict(rank=rank, case=case, mib=mib, batch=batch, us=samples)),
        file=f,
        flush=True,
    )


try:
    with open(f"data/rank-{world}-{rank:02}.jsonl", "x") as f:
        sync()
        if world == 32:
            screen(f)
        for op in ("all_reduce", "all_gather", "all_to_all"):
            for size in (0.0625, 1, 4, 16, 64, 256):
                bench(op, size, f)
                if rank == 0:
                    print(op, size, flush=True)
        sync()
finally:
    dist.destroy_process_group()
