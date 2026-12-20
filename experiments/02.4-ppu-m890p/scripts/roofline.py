"""Single visible CUDA GPU. Print one JSON record per case and round."""

import json
import os
import subprocess
import sys
from statistics import median

import torch


def idle_check(max_processes):
    gpu = os.environ["CUDA_VISIBLE_DEVICES"]
    if not gpu.isdecimal():
        raise ValueError("Select a single GPU by index")
    pids = subprocess.check_output(
        ["ppu-smi", "-i", gpu, "--query-compute-apps=pid", "--format=csv,noheader"],
        text=True,
    ).split()
    if len(pids) > max_processes:
        raise RuntimeError("Unexpected GPU process. Stop measuring.")


def measure(op):
    start, end = (torch.cuda.Event(enable_timing=True) for _ in range(2))
    for i in range(64):
        op(i)
    torch.cuda.synchronize()
    samples = []
    for i in range(100):
        start.record()
        op(i)
        end.record()
        end.synchronize()
        samples.append(start.elapsed_time(end))
    return samples


def run(case, size, iteration):
    opts = dict(device="cuda", dtype=torch.bfloat16)
    if case == "copy":
        a = torch.randn(size * 2**19, **opts)
        b = torch.empty_like(a)
        samples = measure(lambda i: b.copy_(a))
        assert torch.equal(a, b)
        unit = "TB/s"
        work = 2 * a.numel() * a.element_size()
    else:
        k = 8192 if case == "compute" else 4096
        a = torch.randn(size, k, **opts)
        weights = [
            torch.randn(k, k, **opts) for _ in range(16 if case == "rotate" else 1)
        ]
        out = torch.empty_like(a)
        samples = measure(lambda i: torch.mm(a, weights[i % len(weights)], out=out))
        assert torch.isfinite(out).all().item()
        unit = "TFLOP/s"
        work = 2 * size * k * k
    idle_check(1)
    print(
        json.dumps(
            dict(
                case=case,
                size=size,
                iteration=iteration,
                unit=unit,
                rate=work / (median(samples) * 1e9),
                samples_ms=samples,
                torch=torch.__version__,
                capability=torch.cuda.get_device_capability(),
                gpu=os.environ["CUDA_VISIBLE_DEVICES"],
            ),
            allow_nan=False,
        ),
        flush=True,
        file=output,
    )


if __name__ == "__main__":
    output = open(sys.argv[1], "x")
    idle_check(0)
    torch.manual_seed(42)
    cases = [("copy", s) for s in (128, 512, 1024)] + [("compute", 8192)]
    cases += [(c, m) for m in (64, 256, 1024, 4096) for c in ("reuse", "rotate")]
    for r in range(5):
        for name, size in cases if r % 2 == 0 else reversed(cases):
            run(name, size, r + 1)
