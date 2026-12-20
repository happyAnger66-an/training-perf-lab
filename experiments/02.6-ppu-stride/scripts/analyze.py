"""Check archived runs and compute within-run throughput changes."""

import csv
import hashlib
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PADS = (
    (0, 0),
    (16, 0),
    (0, 16),
    (16, 16),
    (32, 32),
    (64, 0),
    (0, 64),
    (64, 64),
    (128, 128),
    (256, 256),
    (512, 512),
)
KERNELS = ("reg4", "tensor16")
SEEDS = (42, 43)
N = 4096


def verify(data, extra):
    files = {
        "before.csv",
        "after.csv",
        "pre-42.csv",
        "pre-43.csv",
        "compiler.txt",
        "run-42.jsonl",
        "run-43.jsonl",
        *extra,
    }
    for line in (data / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if (
            name not in files
            or hashlib.sha256((data / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(name)
        files.remove(name)
        if name.endswith(".csv"):
            with (data / name).open() as f:
                cards = list(csv.reader(f, skipinitialspace=True))
            assert (
                len(cards) == 8
                and cards[7][:2] == ["7", "ZW-M890P"]
                and float(cards[7][2]) < 1024
            )
    if files or not __debug__:
        raise ValueError("Missing checksums or assertions disabled")


def collect(data, seed, keys):
    times = {key: {} for key in keys}
    for line in (data / f"run-{seed}.jsonl").read_text().splitlines():
        row = json.loads(line)
        assert row["seed"] == seed and row["checked"] == N * N and row["batch"] == 2
        samples = row["us"]
        assert len(samples) == 7 and all(isfinite(x) and x > 0 for x in samples)
        key = row["kernel"], row["original"], row["pad_a"], row["pad_b"]
        group = times[key]
        assert row["round"] not in group
        group[row["round"]] = median(samples)
    assert all(sorted(g) == list(range(1, 6)) for g in times.values())
    return {key: median(g.values()) for key, g in times.items()}


def summarize(case, times, ref):
    row = {}
    for seed, values in times.items():
        us = values[case]
        row[f"ms{seed}"] = us / 1000
        row[f"tf{seed}"] = 2 * N**3 / us / 1e6
        row[f"speedup{seed}"] = values[ref] / us
    return row


def save(path, rows):
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow(
                {k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()}
            )


def analyze(data, out, sources=ROOT.parent):
    verify(data, {"padded.cuh"})
    original = (sources / "02.3-cuda-gemm/scripts/kernels.cuh").read_text()
    generated = run_path(str(ROOT / "scripts/variants.py"))["variants"](original)
    assert generated == (data / "padded.cuh").read_text()
    keys = [(v, True, 0, 0) for v in KERNELS] + [
        (v, False, a, b) for a, b in PADS for v in KERNELS
    ]
    times = {s: collect(data, s, keys) for s in SEEDS}
    rows = []
    for key in keys:
        v, original, a, b = key
        rows.append(
            dict(
                kernel=v,
                original=original,
                pad_a=a,
                pad_b=b,
                **summarize(key, times, (v, False, 0, 0)),
            )
        )
    out.mkdir(exist_ok=True)
    save(out / "stride.csv", rows)

    reuse = data / "reuse"
    verify(reuse, {"padded.cuh"})
    assert generated == (reuse / "padded.cuh").read_text()
    keys = [(v, v in KERNELS, 0, 0) for v in (*KERNELS, "1x1", "1x2", "2x1", "2x2")]
    times = {s: collect(reuse, s, keys) for s in SEEDS}
    rows = []
    for key in keys:
        raw = summarize(key, times, keys[1])
        ms = median(raw[f"ms{s}"] for s in SEEDS)
        rows.append(dict(kernel=key[0], median_ms=ms, tf=2 * N**3 / ms / 1e9, **raw))
    save(out / "reuse.csv", rows)
    trace = data / "trace"
    digest, name = (trace / "SHA256SUMS").read_text().split()
    if (
        name != "events.jsonl"
        or hashlib.sha256((trace / name).read_bytes()).hexdigest() != digest
    ):
        raise ValueError(name)
    events = list(map(json.loads, (trace / name).read_text().splitlines()))
    assert len(events) == 70
    rows = []
    for label in ("reg4", "tensor16", "pad0", "pad64", "1x2", "2x1", "2x2"):
        group = [x for x in events if x["case"] == label]
        assert len(group) == 10 and all(x["us"] > 0 for x in group)
        first = group[0]
        assert all(
            x[k] == first[k]
            for k in ("kernel", "grid", "block", "regs", "shared")
            for x in group
        )
        rows.append(
            dict(
                case=label,
                ms=median(x["us"] for x in group) / 1000,
                grid="x".join(map(str, first["grid"])),
                block="x".join(map(str, first["block"])),
                regs=first["regs"],
                shared_bytes=first["shared"],
            )
        )
    save(out / "trace.csv", rows)


if __name__ == "__main__":
    analyze(ROOT / "data", ROOT / "reports")
