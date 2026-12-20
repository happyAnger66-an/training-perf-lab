"""Rebuild the parity tables, using archived samples and previous lesson scripts."""

import csv
import hashlib
import json
import math
import sys
from pathlib import Path
from runpy import run_path
from statistics import mean, median

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
SIZES = (1, 8, 32, 64, 128, 256, 512, 1024, 2048, 4096)


def read(path):
    return list(map(json.loads, path.read_text().splitlines()))


def verify():
    expected = {
        "before.json",
        "after.json",
        "device.json",
        "long.jsonl",
        "warmup.jsonl",
        "timing.jsonl",
    }
    expected.update(f"activity-{m}.json" for m in SIZES)
    expected.update(
        f"native{i}/{name}"
        for i in (1, 2)
        for name in ["before.csv", "after.csv", "toolchain.txt", "raw.jsonl"]
    )
    for line in (DATA / "SHA256SUMS").read_text().splitlines():
        sha, name = line.split()
        if (
            name not in expected
            or sha != hashlib.sha256((DATA / name).read_bytes()).hexdigest()
        ):
            raise ValueError(name)
        expected.remove(name)
    if expected:
        raise ValueError(expected)


def save(out, table, rows):
    with (out / f"{table}.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 5) if isinstance(v, float) else v for k, v in row.items()}
            )


def protocol(records, m, w):
    count = 100 if w == 64 else 200
    rows = [r for r in records if r["m"] == m and r["warmup"] == w]
    assert len(rows) == 5
    for r in rows:
        assert r["n"] == r["k"] == 4096 and r["dtype"] == "bfloat16"
        assert r["repeat"] == len(r["samples_ms"]) == count and min(r["samples_ms"]) > 0
    us = median(median(r["samples_ms"]) for r in rows) * 1000
    p90 = (
        median(sorted(r["samples_ms"])[math.ceil(0.9 * count) - 1] for r in rows) * 1000
    )
    return us, p90, 2 * m * 4096**2 / us / 1e6


def compare_protocols(exp, out):
    for name, source, keys in [
        (
            "long",
            "01-gemm/data/worker-gemm-clean.jsonl",
            [(m, 500) for m in (64, 256, 1024, 4096)],
        ),
        ("warmup", "02-roofline/data/worker-warmup.jsonl", [(4096, 64), (4096, 500)]),
    ]:
        p, h = read(DATA / f"{name}.jsonl"), read(exp / source)
        assert len(p) == len(h) == 5 * len(keys)
        assert [(r["m"], r["warmup"]) for r in p] == [(r["m"], r["warmup"]) for r in h]
        table = []
        for m, w in keys:
            a, b, c = protocol(p, m, w)
            d, e, f = protocol(h, m, w)
            table.append(
                dict(
                    m=m,
                    warmup=w,
                    ppu_us=a,
                    ppu_p90_us=b,
                    ppu_tf=c,
                    h200_us=d,
                    h200_p90_us=e,
                    h200_tf=f,
                    h200_over_ppu=f / c,
                )
            )
        save(out, name, table)


def profile(exp, out):
    ref = exp / "02.2-ncu"
    hrows = run_path(str(ref / "scripts/analyze.py"))["collect"](ref / "data")
    data = read(DATA / "timing.jsonl")
    assert len(data) == 50
    rows = []
    for m, h in zip(SIZES, hrows, strict=True):
        assert h["m"] == m
        groups = [r for r in data if r["m"] == m]
        assert [r["round"] for r in groups] == list(range(1, 6))
        assert all(
            len(r["samples_us"]) == 100 and min(r["samples_us"]) > 0 for r in groups
        )
        us = median(median(r["samples_us"]) for r in groups)
        trace = json.loads((DATA / f"activity-{m}.json").read_text())
        assert all(r["m"] == m and r["duration_us"] > 0 for r in trace)
        red = [
            r
            for r in trace
            if r["kernel"].startswith(("void gemv_reduce_op", "reduction_"))
        ]
        main = [r for r in trace if r not in red]
        assert len(main) == 10 and len(red) in (0, 10)
        first = main[0]
        assert all(r[k] == first[k] for r in main for k in ("kernel", "grid", "block"))
        a = mean(r["duration_us"] for r in main)
        b = sum(r["duration_us"] for r in red) / 10
        rows.append(
            dict(
                m=m,
                ppu_us=us,
                h200_us=h["event_us"],
                h200_over_ppu=us / h["event_us"],
                ppu_tf=2 * m * 4096**2 / us / 1e6,
                h200_tf=h["tflops"],
                ppu_main_us=a,
                ppu_reduce_us=b,
                ppu_reduce_pct=b / (a + b) * 100,
                h200_main_us=h["main_us"],
                h200_reduce_us=h["reduce_us"],
                ppu_grid="x".join(map(str, first["grid"])),
                ppu_threads=math.prod(first["block"]),
                ppu_reg=first["registers per thread"],
                ppu_shared=first["shared memory"],
                ppu_kernel=first["kernel"],
            )
        )
    save(out, "profile", rows)
    return rows


def native(exp, out):
    ref = exp / "02.3-cuda-gemm"
    summarize = run_path(str(ref / "scripts/analyze.py"))["summarize"]
    runs = [
        summarize(read(path / "raw.jsonl"))
        for path in (
            DATA / "native1",
            DATA / "native2",
            ref / "data/run1",
            ref / "data/run2",
        )
    ]
    rows = []
    for a, b, c, d in zip(*runs, strict=True):
        assert len({(r["size"], r["version"]) for r in (a, b, c, d)}) == 1
        rows.append(
            dict(
                n=a["size"],
                version=a["version"],
                ppu_tf1=a["tflops"],
                ppu_tf2=b["tflops"],
                h200_tf1=c["tflops"],
                h200_tf2=d["tflops"],
                h200_over_ppu1=c["tflops"] / a["tflops"],
                h200_over_ppu2=d["tflops"] / b["tflops"],
                ppu_us=a["median_us"],
                ppu_vs_naive=a["speedup"],
            )
        )
    save(out, "native", rows)


def sustained(exp, out):
    # Same interval selection as 02.1. Keep per-card and per-round observations separate.
    rows = []
    for device, base in [
        ("ppu", exp / "02.4-ppu-m890p"),
        ("h200", exp / "02.1-gpu-sustained-performance"),
    ]:
        if device == "h200":
            raw = read(base / "data/windows.jsonl")
        for i in range(4 if device == "ppu" else 3):
            if device == "ppu":
                data = read(base / f"data/steady-{i}.jsonl")
            else:
                data = [
                    [r["n"], r["t"], r["end"], r["count"], r["ms"]]
                    for r in raw
                    if r["round"] == i + 1
                ]
            for size in (4096, 8192, 16384):
                windows = [r for r in data if r[0] == size]
                start = windows[0][1]
                assert 120 <= windows[-1][2] - start < 121

                def rate(a, b):
                    selected = [
                        r for r in windows if a <= (r[1] + r[2]) / 2 - start < b
                    ]
                    return (
                        2
                        * size**3
                        * sum(r[3] for r in selected)
                        / sum(r[4] for r in selected)
                        / 1e9
                    )

                rows.append(
                    dict(
                        device=device,
                        n=size,
                        node=i if device == "ppu" else 0,
                        trial=1 if device == "ppu" else i + 1,
                        first_s=rate(0, 1),
                        steady=rate(10, 120),
                        last10=rate(110, 120),
                    )
                )
    save(out, "steady", rows)


def rebuild(exp, out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    verify()
    out.mkdir(exist_ok=True)
    compare_protocols(exp, out)
    profile(exp, out)
    native(exp, out)
    sustained(exp, out)


if __name__ == "__main__":
    rebuild(Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT.parent, ROOT / "reports")
