"""Offline replay of slowest-rank windows and algbw/busbw metrics. Python 3.10+."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median, mean
import sys

ROOT = Path(__file__).resolve().parents[1]
MIB = 2**20
QUIZ = 300_000_000
OPS = ("all_reduce", "all_gather", "all_to_all", "reduce_scatter")
SIZES = (4096, 16384, 65536, 262144, *(2**i for i in range(20, 30)))


def metrics(n, op, size, us):
    alg = size / (1000 * us)
    return alg, alg * (n-1) / n * (2 if op == "all_reduce" else 1)


def verified(data):
    manifest = (data/"SHA256SUMS").read_text().splitlines()
    digests = {name: sha for sha, name in (line.split() for line in manifest)}
    expected = {"sdk.txt", "before.csv", "after.csv", "start.txt", "end.txt"}
    expected.update(f"{trial}-{algo}-{n}-{r}.jsonl" for trial in "AB"
                    for algo, n in [("Ring", 4), ("auto", 2), ("auto", 4), ("auto", 8)]
                    for r in range(n))
    if set(digests) != expected or len(manifest) != len(expected):
        raise ValueError("Unexpected file list")
    for name, sha in digests.items():
        if hashlib.sha256((data/name).read_bytes()).hexdigest() != sha:
            raise ValueError(f"Changed archive: {name}")
    for name in ("before.csv", "after.csv"):
        rows = list(csv.reader((data/name).read_text().splitlines(), skipinitialspace=True))
        if (len(rows) != 8 or any(int(g[0]) != i or float(g[2]) != 9 or
                int(g[4]) > 100 or int(g[5]) > 5 for i, g in enumerate(rows))):
            raise ValueError("Busy or unexpected GPU")


def slowest(windows):
    return [max(ranks) for ranks in zip(*windows, strict=True)]


def collect(data, trial, algo, n):
    cases = {(op, s): [] for op in OPS for s in SIZES} if algo == "auto" else {}
    if n == 4:
        cases["all_reduce", QUIZ] = []
    for rank in range(n):
        seen = set()
        for line in (data/f"{trial}-{algo}-{n}-{rank}.jsonl").read_text().splitlines():
            r = json.loads(line)
            key = (r["case"], r["bytes"])
            if (key not in cases or key in seen or len(r["us"]) != 15 or
                    r["mib"] * MIB != r["bytes"] or
                    r["batch"] != (16 if r["bytes"] <= 4*MIB else 4) or
                    (r["trial"], r["algo"], r["world"], r["rank"]) != (trial, algo, n, rank) or
                    not all(math.isfinite(v) and v > 0 for v in r["us"])):
                raise ValueError("Bad rank record")
            seen.add(key)
            cases[key].append(r["us"])
        if seen != cases.keys():
            raise ValueError("Incomplete sweep")
    for (op, size), windows in cases.items():
        values = slowest(windows)
        us = median(values)
        alg, bus = metrics(n, op, size, us)
        yield dict(trial=trial, algo=algo, n=n, op=op, size=size, us=us, alg_GBs=alg,
                   bus_GBs=bus, pct450=100*bus/450, min_us=min(values), max_us=max(values))


def fit(rows):
    # x in decimal kB, y in us. kB/us is GB/s.
    points = [(r["size"]/1000, r["us"]) for r in rows if r["size"] >= 16*MIB]
    x, y = zip(*points)
    mx, my = mean(x), mean(y)
    slope = sum((a-mx)*(b-my) for a, b in points)/sum((a-mx)**2 for a in x)
    alpha = my - mx*slope
    small = next(r["us"] for r in rows if r["size"] == 4096)
    hits = [r["size"] for r in rows if r["pct450"] >= 90]
    return dict(trial=rows[0]["trial"], n=rows[0]["n"], alpha_us=alpha,
                alg_GBs=1/slope, small_us=small, predicted_small_us=alpha+4.096*slope,
                small_error_pct=100*((alpha+4.096*slope)/small-1), first90_bytes=min(hits, default=""))


def write(path, rows):
    with path.open("w") as f:
        out = csv.DictWriter(f, list(rows[0]), lineterminator="\n")
        out.writeheader()
        for r in rows:
            out.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in r.items()})


def replay(data, dest):
    verified(data)
    dest.mkdir(exist_ok=True, parents=True)
    rows, fits = [], []
    for trial in "AB":
        rows.extend(collect(data, trial, "Ring", 4))
        for n in (2, 4, 8):
            series = list(collect(data, trial, "auto", n))
            rows.extend(series)
            fits.append(fit([r for r in series if r["op"] == "all_reduce" and r["size"] != QUIZ]))
    write(dest/"summary.csv", rows)
    write(dest/"fits.csv", fits)
    ppu = ROOT.parent/"02.5-ppu-gemm/reports/comm.csv"
    with ppu.open() as f:
        baseline = {(r["op"], int(float(r["mib"])*MIB)): float(r["GBps8"])
                    for r in csv.DictReader(f)}
    comparisons = []
    for (op, size), old in baseline.items():
        a, b = [r["alg_GBs"] for r in rows if (r["n"], r["op"], r["size"]) == (8, op, size)]
        comparisons.append(dict(op=op, size=size, PPU=old, H200_A=a, H200_B=b,
                                ratio_A=a/old, ratio_B=b/old))
    write(dest/"comparison.csv", comparisons)


if __name__ == "__main__":
    replay(ROOT/"data", Path(sys.argv[1]) if len(sys.argv)>1 else ROOT/"reports")
