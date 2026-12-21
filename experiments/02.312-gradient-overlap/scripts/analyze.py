"""Recompute worst-rank latency and PCCL kernel intersections on the same rank."""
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


MODES = ("flat", "late", "wait", "early")
SHAPES = (128, 512, 2048)


def trace(r, nominal):
    labels = r["labels"]
    events = r["events"]
    comm, compute = [], []
    for idx, lane, t, d in events:
        assert t >= 0 and d > 0
        name = labels[idx].lower()
        is_ar = "allreduce" in name and "pccl" in name
        (comm if is_ar else compute).append((t, t+d))
    count = 1 if r["mode"] == "flat" else 2
    assert len(comm) == 64 * count and len(compute) % 64 == 0
    for seq in (comm, compute):
        assert all(b <= c+.002 for (_, b), (c, _) in zip(seq, seq[1:]))
    duration = max(b for _, b in comm+compute)/64
    pos = 0
    overlap = 0.
    for j, (a, b) in enumerate(comm):
        while pos < len(compute) and compute[pos][1] <= a:
            pos += 1
        i = pos
        while i < len(compute) and compute[i][0] < b:
            c, d = compute[i]
            shared = max(0, min(b, d)-max(a, c))
            if r["mode"] != "early" or j % 2:
                assert shared <= .002
            overlap += shared
            i += 1
    total = sum(b-a for a, b in comm)
    assert 0 <= overlap <= total+.01
    bias = duration/nominal-1
    return dict(ar_events=len(comm), bias=bias, intersects=int(overlap > .01),
                comm_us=total/64 if abs(bias) <= .05 else "",
                overlap_us=overlap/64 if abs(bias) <= .05 else "",
                fraction=overlap/total if abs(bias) <= .05 else "")


def collect(root=ROOT):
    timings, traces = [], []
    for folder, seed in (("measure", 42), ("replicate", 142)):
        path = root/"data"/folder
        verify(path, (6, 7), ("links.txt", "rank-0.jsonl", "rank-1.jsonl"))
        links = (path/"links.txt").read_text().splitlines()
        assert len(links) == 2 and links[0].split()[8] == links[1].split()[7] == "ICN8"
        ranked = []
        for rank in range(2):
            rows = {}
            for r in map(json.loads, (path/f"rank-{rank}.jsonl").read_text().splitlines()):
                assert (r["seed"], r["rank"], r["steps"]) == (seed, rank, 64)
                assert r["byte_diff"] == 0 and 0 <= r["grad_rel"] < 1.e-4
                assert 0 <= r["weight_max_abs"] < 1.e-5
                key = r["rows"], r["mode"], r["round"]
                assert key not in rows
                rows[key] = r
            assert len(rows) == 72
            ranked.append(rows)
        assert list(ranked[0]) == list(ranked[1])
        for n in SHAPES:
            for mode in MODES:
                config = dict(seed=seed, rows=n, mode=mode)
                for i in range(5):
                    pair = [rs[n, mode, i] for rs in ranked]
                    assert all(min(x["wall_us"], x["device_us"]) > 0 for x in pair)
                    timings.append(dict(**config, trial=i,
                                        wall_us=max(x["wall_us"] for x in pair),
                                        device_us=max(x["device_us"] for x in pair)))
                for rank, rs in enumerate(ranked):
                    nominal = median(rs[n, mode, i]["device_us"] for i in range(5))
                    traces.append(dict(**config, rank=rank, **trace(rs[n, mode, 5], nominal)))
    return timings, traces


def summarize(pair):
    timings, traces = pair
    for n in SHAPES:
        def samples(mode, seed):
            return [x["wall_us"] for x in timings if x["rows"] == n
                    and x["mode"] == mode and x["seed"] == seed]
        def time(mode):
            return median(median(samples(mode, s)) for s in (42, 142))
        for mode in MODES:
            row = dict(rows=n, mode=mode, wall_us=time(mode))
            for ref in ("flat", "late", "wait"):
                pairs = []
                for s in (42, 142):
                    a, b = samples(ref, s), samples(mode, s)
                    pairs.append((median(a)/median(b), sum(x>y for x,y in zip(a,b))))
                row[ref+"_speed"] = time(ref)/time(mode)
                row[ref+"_a"], row[ref+"_b"] = pairs[0][0], pairs[1][0]
                row[ref+"_gate"] = int(gate(pairs))
            subset = [x for x in traces if x["rows"] == n and x["mode"] == mode]
            valid = [x for x in subset if x["fraction"] != ""]
            yield dict(**row, valid=len(valid), with_overlap=sum(x["intersects"] for x in subset),
                       fraction=median(x["fraction"] for x in valid) if len(valid)==4 else "")


def main(dest):
    pair = collect()
    write(dest/"samples.csv", pair[0])
    write(dest/"traces.csv", pair[1])
    write(dest/"summary.csv", list(summarize(pair)))


if __name__ == "__main__":
    main(ROOT/"reports")
