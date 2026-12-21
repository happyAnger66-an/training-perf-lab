"""Hold eight ranks and sizes fixed, change NCCL_ALGO only."""
import json
from pathlib import Path
import sys
import os
from datetime import timedelta
import torch
import torch.distributed as dist
from bench import benchmark

rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda", rank), timeout=timedelta(seconds=60))
try:
    step = sys.argv[2]
    assert dist.get_world_size() == 8 and step.split("-")[1] == os.environ.get("NCCL_ALGO", "auto")
    with (Path(sys.argv[1]) / f"{step}-{rank}.jsonl").open("x") as f:
        for size in ((256, 512) if step.startswith("A") else (512, 256)):
            print(json.dumps(benchmark("all_reduce", size, rank, 8)), file=f)
    dist.barrier()
finally:
    dist.destroy_process_group()
