"""Validate and summarize the two worker runs without a GPU."""
import json
import math
from pathlib import Path
from statistics import median
import sys

root = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(root))
from src.roofline import estimate


def load(name):
    path = Path(__file__).resolve().parents[1] / "data" / name
    if len(sys.argv) > 1:
        path = Path(sys.argv[1]) / ("results.jsonl" if "roofline" in name else "warmup.jsonl")
    return [json.loads(line) for line in path.read_text().splitlines()]


rows = load("worker-roofline.jsonl")
assert len(rows) == 60


def rate(case, size):
    group = [r for r in rows if r["case"] == case and r["size"] == size]
    assert sorted(r["iteration"] for r in group) == [1, 2, 3, 4, 5]
    for r in group:
        t = r["samples_ms"]
        assert len(t) == 100 and min(t) > 0
        work = 2 * size * (2**20 if case == "copy" else (8192 if case == "compute" else 4096)**2)
        assert math.isclose(work / median(t) / 1e9, r["rate"])
    return median(r["rate"] for r in group)


for size in (128, 512, 1024):
    print(f"{size} MiB: {rate('copy', size):.4f} TB/s")
bw, compute = rate("copy", 1024), rate("compute", 8192)
print(f"8192 GEMM: {compute:.2f} TFLOP/s, knee: {compute / bw:.2f} FLOP/B")
print("M   FLOP/B  model  reuse  rotate  loss%  model_us")
for m in (64, 256, 1024, 4096):
    ai, model, us = estimate(m, 4096, 4096, bw, compute)
    reuse, rotate = rate("reuse", m), rate("rotate", m)
    print(m, *(round(x, 2) for x in (ai, model, reuse, rotate, 100*(1-rotate/reuse), us)))

cross = load("worker-warmup.jsonl")
assert len(cross) == 10
for warm, count in [(64, 100), (500, 200)]:
    groups = [r["samples_ms"] for r in cross if r["warmup"] == warm]
    assert len(groups) == 5 and all(len(t) == count and min(t) > 0 for t in groups)
    for n in sorted({100, count}):
        values = [2 * 4096**3 / median(t[:n]) / 1e9 for t in groups]
        print(f"warmup={warm} n={n} median={median(values):.2f} TFLOP/s")
