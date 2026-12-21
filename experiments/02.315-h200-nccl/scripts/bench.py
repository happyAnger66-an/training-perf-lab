"""Single-node BF16 NCCL sweep. Reuse 02.5's rank-local timing and correctness checks."""
from datetime import timedelta
import json
import os
from pathlib import Path
import runpy
import sys
import torch
import torch.distributed as dist

BASE = Path(__file__).resolve().parents[2] / "02.5-ppu-gemm/scripts/collectives.py"
benchmark = runpy.run_path(str(BASE))["benchmark"]
SIZES = [4096, 16384, 65536, 262144] + [2**i for i in range(20, 30)]
OPS = ["all_reduce", "all_gather", "all_to_all", "reduce_scatter"]


def main(out, trial):
    rank = int(os.environ["LOCAL_RANK"])
    world = int(os.environ["WORLD_SIZE"])
    algo = os.environ.get("NCCL_ALGO", "auto")
    if world not in (2, 4, 8) or algo not in ("Ring", "auto") or (algo == "Ring" and world != 4):
        raise ValueError("Unexpected configuration")
    torch.cuda.set_device(rank)
    dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=timedelta(seconds=60))
    try:
        cases = [(op, size) for op in OPS for size in SIZES] if algo == "auto" else []
        if world == 4:
            cases.append(("all_reduce", 300_000_000))
        if trial == "B":
            cases.reverse()
        with (out / f"{trial}-{algo}-{world}-{rank}.jsonl").open("x") as f:
            for op, size in cases:
                row = benchmark(op, size / 2**20, rank, world)
                row.update(trial=trial, algo=algo, bytes=size)
                print(json.dumps(row), file=f, flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
