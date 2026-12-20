"""BF16 collectives on 8, 16 or 32 ranks. Run with torchrun, one process per card."""

import json
import os
import sys
import time
from datetime import timedelta
from pathlib import Path

import torch
import torch.distributed as dist


def benchmark(op, mib, rank, world):
    count = int(mib * 2**19)
    opts = dict(device="cuda", dtype=torch.bfloat16)
    if op == "all_reduce":
        a = torch.ones(count, **opts)

        def step():
            dist.all_reduce(a)

        step()
        assert (a == world).all().item()
        a.zero_()
    elif op == "reduce_scatter":
        a = torch.empty(count, **opts)
        b = torch.empty(count // world, **opts)
        for j, chunk in enumerate(a.chunk(world)):
            chunk.fill_(j % 7 + 1)

        def step():
            dist.reduce_scatter_tensor(b, a)

        step()
        assert (b == world * (rank % 7 + 1)).all().item()
    elif op == "all_gather":
        a = torch.full((count // world,), rank, **opts)
        b = torch.empty(count, **opts)

        def step():
            dist.all_gather_into_tensor(b, a)

        step()
        assert (
            (b.view(world, -1) == torch.tensor(list(range(world)), **opts)[:, None])
            .all()
            .item()
        )
    else:
        assert op == "all_to_all"
        a = torch.empty(count, **opts)
        b = torch.empty_like(a)
        for j, chunk in enumerate(a.chunk(world)):
            chunk.fill_(rank + 3 * j)

        def step():
            dist.all_to_all_single(b, a)

        step()
        expected = torch.tensor([j + 3 * rank for j in range(world)], **opts)
        assert (b.view(world, -1) == expected[:, None]).all().item()
    for _ in range(10):
        step()
    batch = 16 if mib <= 4 else 4
    samples = []
    for _ in range(15):
        torch.cuda.synchronize()
        dist.barrier()
        torch.cuda.synchronize()
        start = time.perf_counter()
        for _ in range(batch):
            step()
        torch.cuda.synchronize()
        samples.append((time.perf_counter() - start) * 1e6 / batch)
    return dict(world=world, rank=rank, case=op, mib=mib, batch=batch, us=samples)


if __name__ == "__main__":
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group(
        "nccl", device_id=torch.device("cuda", local), timeout=timedelta(seconds=100)
    )
    world = dist.get_world_size()
    rank = dist.get_rank()
    try:
        assert world in (8, 16, 32)
        with (Path(sys.argv[1]) / f"comm-{world}-{rank:02}.jsonl").open("x") as f:
            for op in ("all_reduce", "all_gather", "all_to_all", "reduce_scatter"):
                for mib in (0.0625, 1, 4, 16, 64, 256):
                    print(
                        json.dumps(benchmark(op, mib, rank, world)), file=f, flush=True
                    )
        dist.barrier()
    finally:
        dist.destroy_process_group()
    if rank == 0:
        time.sleep(3)
