"""Time BF16 square GEMM blocks, concurrently sampling the same GPU via NVML."""
import argparse
import datetime
import json
import os
from pathlib import Path
import subprocess
import threading
import time

import torch
from monitor import Monitor


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("out", type=Path)
    parser.add_argument("--seconds", type=float, default=120)
    parser.add_argument("--rounds", type=int, default=3)
    args = parser.parse_args()
    if args.seconds <= 0 or args.rounds <= 0:
        parser.error("duration and rounds must be positive")
    gpu = int(os.environ["CUDA_VISIBLE_DEVICES"])
    out = args.out
    out.mkdir(parents=True, exist_ok=False)
    mon = Monitor(gpu, out / "telemetry.jsonl")
    if mon.pids():
        raise RuntimeError("GPU is occupied")
    torch.manual_seed(42)
    torch.cuda.init()
    props = torch.cuda.get_device_properties(0)
    torch.ones(1, device="cuda")
    mon.owner = mon.pids()
    if len(mon.owner) != 1:
        raise RuntimeError("Cannot isolate GPU")
    topo = subprocess.check_output(["nvidia-smi","topo","-m"], text=True)
    links = [line.split()[:9] for line in topo.splitlines() if line.startswith("GPU") and "NV" in line]
    info = dict(mon.info(), index=gpu, sm_count=props.multi_processor_count, name=props.name,
                cc=torch.cuda.get_device_capability(), memory=props.total_memory, gpu_links=links,
                torch=torch.__version__, cuda=torch.version.cuda, seconds=args.seconds,
                rounds=args.rounds, utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),
                driver=mon.nv.nvmlSystemGetDriverVersion())
    (out / "device.json").write_text(json.dumps(info, indent=2, default=str))
    monitor = threading.Thread(target=mon.loop, daemon=True)
    monitor.start()
    try:
        sizes = [4096, 8192, 16384]
        with (out / "windows.jsonl").open("x") as f:
            for r in range(args.rounds):
                offset = r % 3
                for n in sizes[offset:] + sizes[:offset]:
                    mon.check()
                    count = 512 // (n//4096)**3
                    a = torch.randn(n,n,device="cuda",dtype=torch.bfloat16)
                    b = torch.randn_like(a)
                    c = torch.empty_like(a)
                    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
                    for _ in range(3):
                        torch.mm(a,b,out=c)
                    torch.cuda.synchronize()
                    time.sleep(3)
                    print("start", r+1,n,flush=True)
                    t0 = time.monotonic()
                    while time.monotonic()-t0 < args.seconds:
                        mon.check()
                        t = time.monotonic()
                        start.record()
                        for _ in range(count):
                            torch.mm(a,b,out=c)
                        end.record()
                        end.synchronize()
                        stop = time.monotonic()
                        ms = start.elapsed_time(end)
                        print(json.dumps(dict(round=r+1,n=n,t=t,end=stop,count=count,ms=ms,
                                              tflops=2*n**3*count/(ms*1e9))), file=f,flush=True)
                    if not torch.isfinite(c).all().item():
                        raise ValueError("Nonfinite output")
                    del a,b,c
                    print("done", r+1,n,flush=True)
    finally:
        mon.done.set()
        monitor.join()
    mon.check()


if __name__ == "__main__":
    main()
