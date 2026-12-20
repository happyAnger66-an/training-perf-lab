"""Validate the BF16 rank measurements. No accelerator or PyTorch needed."""

import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

OPS = ("all_reduce", "all_gather", "all_to_all", "reduce_scatter")
MIB = (0.0625, 1, 4, 16, 64, 256)
ROOT = Path(__file__).resolve().parents[1]


def collect(data):
    expected = {f"comm-{w}-{i:02}.jsonl" for w in (8, 16, 32) for i in range(w)}
    expected.update(f"pre-{n}-{i}.json" for n in (1, 2, 4) for i in range(n))
    for line in (data / "SHA256SUMS").read_text().splitlines():
        digest, name = line.split()
        if (
            name not in expected
            or hashlib.sha256((data / name).read_bytes()).hexdigest() != digest
        ):
            raise ValueError(name)
        expected.remove(name)
    if expected:
        raise ValueError(expected)
    for n in (1, 2, 4):
        for i in range(n):
            cards = json.loads((data / f"pre-{n}-{i}.json").read_text())["cards"]
            assert len(cards) == 8 and all(
                c["name"] == "ZW-M890P" and float(c["memory.used"]) < 1024
                for c in cards
            )
    measurements = {}
    for w in (8, 16, 32):
        for rank in range(w):
            lines = (data / f"comm-{w}-{rank:02}.jsonl").read_text().splitlines()
            assert len(lines) == len(OPS) * len(MIB)
            for r in map(json.loads, lines):
                assert r["rank"] == rank and r["world"] == w
                assert r["batch"] == (16 if r["mib"] <= 4 else 4)
                assert len(r["us"]) == 15 and all(
                    math.isfinite(x) and x > 0 for x in r["us"]
                )
                measurements[w, r["case"], r["mib"], rank] = r["us"]
    rows = []
    for op in OPS:
        for mib in MIB:
            row = dict(op=op, mib=mib)
            for w in (8, 16, 32):
                windows = zip(
                    *(measurements[w, op, mib, i] for i in range(w)), strict=True
                )
                us = median(max(window) for window in windows)
                row[f"us{w}"] = round(us, 4)
                row[f"GBps{w}"] = round(mib * 2**20 / us / 1e3, 4)
            rows.append(row)
    return rows


def rebuild(out):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    rows = collect(ROOT / "data/comm")
    with (out / "comm.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    rebuild(ROOT / "reports")
