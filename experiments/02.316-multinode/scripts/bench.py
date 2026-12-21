"""One process per rank. Keep the reference checks, timing and BF16 inputs."""
from datetime import timedelta
import json
import os
from pathlib import Path
import runpy
import sys
import torch
import torch.distributed as dist

base = Path(__file__).resolve().parents[2] / "02.5-ppu-gemm/scripts/collectives.py"
benchmark = runpy.run_path(str(base))["benchmark"]


def main(out, trial):
    local = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local)
    dist.init_process_group("nccl", device_id=torch.device("cuda", local),
                            timeout=timedelta(seconds=85))
    rank, world = dist.get_rank(), dist.get_world_size()
    try:
        if local == 0:
            with (out / f"sdk-{rank}.txt").open("x") as f:
                print(torch.__version__, torch.version.cuda, torch.cuda.device_count(), file=f)
        cases = [(op, size) for op in ("all_reduce", "all_gather", "all_to_all", "reduce_scatter")
                 for size in (1/256, 1/16, 1, 4, 16, 64, 256)]
        if trial == "B":
            cases.reverse()
        with (out / f"rank-{rank:02}.jsonl").open("x") as f:
            for op, size in cases:
                result = benchmark(op, size, rank, world)
                print(json.dumps(result), file=f, flush=True)
        dist.barrier()
    finally:
        dist.destroy_process_group()


if __name__ == "__main__":
    main(Path(sys.argv[1]), sys.argv[2])
