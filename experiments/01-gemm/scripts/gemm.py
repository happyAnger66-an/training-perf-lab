"""Emit one JSON record per dense GEMM shape."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter_ns

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.metrics import summarize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    parser.add_argument("--dtype", choices=["float32", "bfloat16"], default="bfloat16")
    for name, default in dict(m=4096, n=4096, k=4096, warmup=10, repeat=50).items():
        parser.add_argument("--" + name, type=int, default=default)
    args = parser.parse_args()
    if min(args.m, args.n, args.k, args.warmup, args.repeat) < 1:
        parser.error("dimensions, warmup and repeat must be positive")
    cuda = args.device == "cuda"
    if cuda and not torch.cuda.is_available():
        parser.error("CUDA unavailable. Use --device cpu --dtype float32 for a smoke test.")
    if cuda and args.dtype == "bfloat16" and not torch.cuda.is_bf16_supported():
        parser.error("BF16 unavailable on this device")
    torch.manual_seed(42)
    opts = dict(device=args.device, dtype=getattr(torch, args.dtype))
    a = torch.randn(args.m, args.k, **opts)
    b = torch.randn(args.k, args.n, **opts)
    out = torch.empty(args.m, args.n, **opts)
    for _ in range(args.warmup):
        torch.mm(a, b, out=out)

    samples = []
    if cuda:
        start = torch.cuda.Event(enable_timing=True)
        end = torch.cuda.Event(enable_timing=True)
        start.record()
        end.record()
        torch.cuda.synchronize()
        for _ in range(args.repeat):
            start.record()
            torch.mm(a, b, out=out)
            end.record()
            end.synchronize()
            samples.append(start.elapsed_time(end))
    else:
        for _ in range(args.repeat):
            before = perf_counter_ns()
            torch.mm(a, b, out=out)
            samples.append((perf_counter_ns() - before) / 1e6)

    print(json.dumps({
        **vars(args), "torch": torch.__version__,
        "hardware": torch.cuda.get_device_name() if cuda else "CPU",
        "cuda_build": torch.version.cuda if cuda else None,
        "timer": "cuda_event" if cuda else "perf_counter_ns",
        "samples_ms": samples,
        **summarize(args.m, args.n, args.k, a.element_size(), samples),
    }, allow_nan=False))


if __name__ == "__main__":
    main()
