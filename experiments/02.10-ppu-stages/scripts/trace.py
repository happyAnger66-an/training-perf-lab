"""Capture device activities separately from timing runs. Retain no host trace."""

import ctypes as ct
import json
import sys
import tempfile
from pathlib import Path

import torch

out = Path(sys.argv[1])
call = ct.CDLL(str((out / "trace.so").resolve())).trace_mm
call.argtypes = [ct.c_int, ct.c_void_p, ct.c_void_p, ct.c_void_p]
call.restype = ct.c_int
torch.manual_seed(42)
n = 4096
opts = dict(device="cuda", dtype=torch.bfloat16)
a, b = [torch.randint(-8, 9, (n, n), **opts) / 8 for _ in range(2)]
c = torch.empty(n, n, device="cuda", dtype=torch.float32)

torch.cuda.synchronize()
with (out / "events.jsonl").open("x") as f:
    names = ["reg4", "single", "bound", "s1", "s2", "s3", "s4", "s5", "s6"]
    if sys.argv[2:] == ["extend"]:
        names += ["s7", "s8"]
    if sys.argv[2:] in (["residency"], ["isa"]):
        import csv
        with (out / "resources.csv").open() as src:
            names = ["reg4"] + [r["case"] for r in csv.DictReader(src)]
    for i, name in enumerate(names):
        x, y = a, b

        def run():
            if call(i, x.data_ptr(), y.data_ptr(), c.data_ptr()):
                raise RuntimeError(name)

        c.fill_(float("nan"))
        torch.cuda.synchronize()
        for _ in range(4):
            run()
        torch.cuda.synchronize()
        if i == 0:
            ref = c.clone()
        assert torch.equal(ref, c)
        with torch.profiler.profile(
            activities=[
                torch.profiler.ProfilerActivity.CPU,
                torch.profiler.ProfilerActivity.CUDA,
            ]
        ) as prof:
            for _ in range(10):
                run()
            torch.cuda.synchronize()
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "trace.json"
            prof.export_chrome_trace(str(path))
            events = [
                e
                for e in json.loads(path.read_text())["traceEvents"]
                if e.get("cat") == "kernel"
            ]
        assert len(events) == 10, (name, len(events))
        for e in events:
            args = e["args"]
            record = dict(
                case=name,
                kernel=e["name"],
                us=e["dur"],
                grid=args["grid"],
                block=args["block"],
                regs=args.get("registers per thread"),
                occupancy=args.get("est. achieved occupancy %"),
                shared=args.get("shared memory"),
            )
            print(json.dumps(record), file=f, flush=True)
