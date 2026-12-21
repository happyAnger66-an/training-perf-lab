"""Check isolated all-reduce configurations with the original 02.5 benchmark."""
from pathlib import Path
from datetime import timedelta
import json
import os
import sys
import runpy
import torch
import torch.distributed as dist

benchmark = runpy.run_path(str(Path(__file__).resolve().parents[2]/"02.5-ppu-gemm/scripts/collectives.py"))["benchmark"]
rank = int(os.environ["LOCAL_RANK"])
torch.cuda.set_device(rank)
dist.init_process_group("nccl", device_id=torch.device("cuda",rank), timeout=timedelta(seconds=60))
try:
    assert dist.get_world_size()==8
    sizes = [1/256,1/16,1,4,16,32,64,128,256,512]
    if sys.argv[2]=="B":
        sizes.reverse()
    with (Path(sys.argv[1])/f"rank-{rank:02}.jsonl").open("x") as f:
        for size in sizes:
            print(json.dumps(benchmark("all_reduce", size, rank, 8)),file=f,flush=True)
finally:
    dist.destroy_process_group()
