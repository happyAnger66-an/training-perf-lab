"""Bounded synthetic BF16 health sample. Never mix these samples with NCCL timings."""
import json
from datetime import datetime, timezone
import pathlib
import subprocess
import sys
import time

def check():
    apps = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"], text=True)
    values = subprocess.check_output(["nvidia-smi", "--query-gpu=memory.used,utilization.gpu,temperature.gpu",
                                      "--format=csv,noheader,nounits"], text=True)
    rows = [list(map(int, r.split(","))) for r in values.splitlines()]
    return not apps.strip() and len(rows) == 8 and all(m<128 and u<5 and t<80 for m,u,t in rows)


def sample():
    if not check():
        return {"state":"busy"}
    import torch
    if torch.cuda.device_count() != 8 or not check():
        return {"state":"busy"}
    n = 8192
    mats = []
    for i in range(8):
        x = torch.ones((n,n), dtype=torch.bfloat16, device=f"cuda:{i}")
        y = torch.full_like(x, 0.5)
        z = torch.empty_like(x)
        torch.mm(x,y,out=z)
        mats.append((x,y,z))
    for i in range(8):
        torch.cuda.synchronize(i)
    start = time.monotonic()
    steps = 0
    while time.monotonic()-start < 30:
        for x,y,z in mats:
            for _ in range(24):
                torch.mm(x,y,out=z)
        for i in range(8):
            torch.cuda.synchronize(i)
        steps += 24
    elapsed = time.monotonic()-start
    verified = [bool(torch.all(z == n/2).item()) for x,y,z in mats]
    return {"state":"ok" if all(verified) else "failed","checked":verified,"steps":steps,
            "seconds":elapsed,"mean_TF_per_card":steps*2*n**3/elapsed/1e12}


if __name__ == "__main__":
    result = sample()
    result["utc"] = datetime.now(timezone.utc).isoformat()
    with pathlib.Path(sys.argv[1]).open("a") as f:
        print(json.dumps(result), file=f)
    if result["state"]=="failed":
        sys.exit(1)
