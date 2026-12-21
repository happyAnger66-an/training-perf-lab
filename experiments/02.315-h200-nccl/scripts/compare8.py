"""Replay the supplementary 8-rank ABBA control; emit CSV on stdout."""
import csv
import hashlib
import json
import sys
from statistics import median
from analyze import ROOT, MIB, slowest, metrics

data = ROOT/"check8"
files = {name: sha for sha, name in (line.split() for line in (data/"SHA256SUMS").read_text().splitlines())}


def read(name):
    raw = (data/name).read_bytes()
    if hashlib.sha256(raw).hexdigest() != files[name]:
        raise ValueError(name)
    return raw.decode().splitlines()


writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["step", "MiB", "us", "alg_GBs", "bus_GBs", "pct450"])
for step in ("A-auto", "A-Ring", "B-Ring", "B-auto"):
    idle = list(csv.reader(read(step+".csv")))
    if len(idle) != 8 or any(int(r[1])>100 or int(r[2])>5 for r in idle):
        raise ValueError("GPU not idle")
    windows = {256: [], 512: []}
    for rank in range(8):
        rows = [json.loads(s) for s in read(f"{step}-{rank}.jsonl")]
        if sorted(r["mib"] for r in rows) != [256,512]:
            raise ValueError("Bad sweep")
        for r in rows:
            if (r["world"], r["rank"], r["case"], r["batch"], len(r["us"])) != (8,rank,"all_reduce",4,15):
                raise ValueError("Bad window")
            windows[r["mib"]].append(r["us"])
    for size, samples in windows.items():
        us = median(slowest(samples))
        alg, bus = metrics(8, "all_reduce", size*MIB, us)
        writer.writerow([step, size, *(round(v, 6) for v in (us, alg, bus, bus/4.5))])
