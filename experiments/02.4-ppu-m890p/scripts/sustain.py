import json
import subprocess
import sys
import threading
import time

import torch
from inventory import state
from roofline import idle_check

node = int(sys.argv[1])
state()
torch.manual_seed(42)
stop = threading.Event()
errors = []


def watch():
    try:
        with open(f"data/sensors-{node}.jsonl", "x") as f:
            while not stop.is_set():
                t = time.monotonic()
                cols = "power.draw,temperature.ppu,utilization.ppu,clocks.sm,clocks.mem"
                result = subprocess.check_output(
                    [
                        "ppu-smi",
                        "-i",
                        "7",
                        "--query-ppu=" + cols,
                        "--format=csv,noheader,nounits",
                    ],
                    text=True,
                    timeout=8,
                )
                vals = list(map(float, result.strip().split(",")))
                print(json.dumps([t, *vals]), file=f, flush=True)
                stop.wait(max(0, 0.5 - (time.monotonic() - t)))
    except Exception as exc:
        errors.append(exc)


def run(n, f):
    args = dict(device="cuda", dtype=torch.bfloat16)
    a = torch.randn(n, n, **args)
    b = torch.randn_like(a)
    c = torch.empty_like(a)
    for _ in range(3):
        torch.mm(a, b, out=c)
    torch.cuda.synchronize()
    idle_check(1)
    count = 512 // (n // 4096) ** 3
    start, end = [torch.cuda.Event(enable_timing=True) for _ in range(2)]
    time.sleep(3)
    print("start", n, flush=True)
    t0 = time.monotonic()
    while time.monotonic() - t0 < 120:
        t = time.monotonic()
        start.record()
        for i in range(count):
            torch.mm(a, b, out=c)
        end.record()
        end.synchronize()
        e = time.monotonic()
        print(json.dumps([n, t, e, count, start.elapsed_time(end)]), file=f, flush=True)
    assert torch.isfinite(c).all().item()
    idle_check(1)
    print("done", n, flush=True)


thread = threading.Thread(target=watch)
thread.start()
try:
    with open(f"data/steady-{node}.jsonl", "x") as f:
        for i in range(3):
            run([4096, 8192, 16384][(node + i) % 3], f)
finally:
    stop.set()
    thread.join()
if errors:
    raise errors[0]
