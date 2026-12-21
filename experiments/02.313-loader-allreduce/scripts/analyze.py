"""Pair two rank timings and test simultaneous copy, AllReduce and compute."""
import csv
import hashlib
import json
import math
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]


def verify(folder, cards, expected):
    if not __debug__:
        raise RuntimeError("Enable assertions")
    lines = (folder/"SHA256SUMS").read_text().splitlines()
    check = {name: h for h, name in (row.split() for row in lines)}
    assert len(check) == len(lines)
    assert set(check) == set(expected) | {"before.csv", "pre.csv", "after.csv", "sdk.txt"}
    for file, digest in check.items():
        assert hashlib.sha256((folder/file).read_bytes()).hexdigest() == digest
    assert (folder/"sdk.txt").read_text().splitlines() == ["version: 2.2.1-184ee6", "2.13.0"]
    for name in ("before", "pre", "after"):
        with (folder/f"{name}.csv").open() as f:
            rows = list(csv.reader(f, skipinitialspace=True))
        for i in cards:
            k, device, mem, util, power = rows[i]
            assert int(k) == i and device == "ZW-M890P" and float(power) == 950
            assert int(mem) < 1024
            if name != "after":
                assert int(util) == 0


def write(dest, rows):
    dest.parent.mkdir(exist_ok=True, parents=True)
    with dest.open("w") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        w.writeheader()
        w.writerows(rows)


def gate(ratios):
    return all(v > 1.03 and wins >= 4 for v, wins in ratios)


CASES = [(m, d) for m in ("flat", "late", "early") for d in (False, True)]


def concurrent(events):
    # Half-open intervals: count an intersection only if it exceeds clock rounding.
    streams = {name: [] for name in ("compute", "reduce", "upload")}
    for kind, lane, t, duration in events:
        assert t >= 0 and duration > 0
        streams[kind].append((t, t+duration))
    assert len(streams["upload"]) == 8 and len(streams["compute"]) % 64 == 0
    def hits(a, b):
        i = 0
        for start, end in a:
            while i < len(b) and b[i][1] <= start:
                i += 1
            for j in range(i, len(b)):
                left, right = b[j]
                if left >= end:
                    break
                lo, hi = max(left, start), min(right, end)
                if hi-lo > .002:
                    yield lo, hi
    gpu = streams["compute"]
    ar = list(hits(streams["reduce"], gpu))
    tx = list(hits(streams["upload"], gpu))
    triple = list(hits(ar, streams["upload"]))
    return dict(reductions=len(streams["reduce"]), ar_hit=int(bool(ar)),
                copy_hit=int(bool(tx)), triple_hit=int(bool(triple)))


def collect(root=ROOT):
    times, traces = [], []
    for tag, seed in (("measure", 42), ("replicate", 142)):
        path = root/"data"/tag
        verify(path, (6, 7), ("links.txt", "rank-0.jsonl", "rank-1.jsonl"))
        ranks = []
        for rank in range(2):
            rows = {}
            for r in map(json.loads, (path/f"rank-{rank}.jsonl").read_text().splitlines()):
                assert (r["rank"], r["seed"], r["byte_diff"]) == (rank, seed, 0)
                assert r["steps"] == (64 if r["round"] == 6 else 768)
                assert len(r["waits_ns"]) == r["steps"]//8
                assert min(r["waits_ns"]) > 0 and r["wall_us"] > 0
                key = r["mode"], r["dual"], r["round"]
                assert key not in rows
                rows[key] = r
            assert len(rows) == 42
            ranks.append(rows)
        assert list(ranks[0]) == list(ranks[1])
        for mode, dual in CASES:
            for r in range(1, 6):
                pair = [d[mode, dual, r] for d in ranks]
                waits = sorted(v/1000 for x in pair for v in x["waits_ns"])
                times.append(dict(seed=seed, mode=mode, dual=int(dual), trial=r,
                                  wall_us=max(x["wall_us"] for x in pair),
                                  next_p50_us=median(waits),
                                  next_p95_us=waits[math.ceil(.95*len(waits))-1]))
            for rank, d in enumerate(ranks):
                t = d[mode, dual, 6]
                detail = concurrent(t["events"])
                assert detail["reductions"] == (64 if mode=="flat" else 128)
                assert not detail["ar_hit"] or mode == "early"
                assert not detail["copy_hit"] or dual
                ref = median(d[mode, dual, i]["wall_us"] for i in range(1, 6))
                traces.append(dict(seed=seed, rank=rank, mode=mode, dual=int(dual),
                                   bias=t["wall_us"]/ref-1, **detail))
    return times, traces


def summarize(pair):
    times, traces = pair
    def samples(c, seed):
        return [r["wall_us"] for r in times if (r["mode"], r["dual"]) == c and r["seed"] == seed]
    def value(c):
        return median(median(samples(c, s)) for s in (42, 142))
    for m, d in CASES:
        case = m, d
        row = dict(mode=m, dual=int(d), wall_us=value(case), global_rows_s=1024e6/value(case))
        for label, ref in [("serial", (m, False)), ("flat", ("flat", d)),
                           ("late", ("late", d)), ("base", ("flat", False))]:
            check = []
            for s in (42, 142):
                a, b = samples(ref, s), samples(case, s)
                check.append((median(a)/median(b), sum(x>y for x,y in zip(a,b))))
            row[label+"_speed"] = value(ref)/value(case)
            row[label+"_a"], row[label+"_b"] = check[0][0], check[1][0]
            row[label+"_pass"] = int(gate(check))
        sub = [r for r in traces if (r["mode"], r["dual"]) == case]
        for key in ("copy_hit","ar_hit","triple_hit"):
            row[key] = sum(r[key] for r in sub)
        yield row


def main(dest):
    pair = collect()
    write(dest/"samples.csv", pair[0])
    write(dest/"traces.csv", pair[1])
    write(dest/"summary.csv", list(summarize(pair)))


if __name__ == "__main__":
    main(ROOT/"reports")
