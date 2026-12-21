"""Recompute wall time, CPU packing and transfer/graph spans for 02.311."""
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


MODES = ("ready", "page0", "pin0", "direct0", "page2", "pin2")


def spans(marks):
    assert len(marks) == 96
    for j, (a, b, c, d) in enumerate(marks):
        assert 0 <= a < b <= c < d
        if j:
            assert a >= marks[j-1][1] and c >= marks[j-1][3]
        if j >= 2:
            assert a >= marks[j-2][3]
    copy = sum(b-a for a, b, c, d in marks)
    compute = sum(d-c for a, b, c, d in marks)
    overlap = sum(max(0, min(b, d)-max(a, c))
                  for a, b, _, _ in marks for _, _, c, d in marks)
    return copy/96, compute/96, overlap/copy


def collect(root=ROOT, reference=ROOT.parent/"02.309-ppu-train-relu-host-309"):
    rows, times = [], {}
    for tag, seed in (("measure", 42), ("replicate", 142)):
        folder = root/"data"/tag
        verify(folder, (7,), ("loader.jsonl", "compiler.txt"))
        header, *runs = map(json.loads, (folder/"loader.jsonl").read_text().splitlines())
        assert header["seed"] == seed and header["file_bytes"] == 637009920
        assert header["device"] == "ZW-M890P" and header["torch"] == "2.13.0"
        old = reference/"data"/tag/f"run-{seed}.jsonl"
        prior, = (r for r in map(json.loads, old.read_text().splitlines())
                  if r["case"] == "t540_3" and r["round"] == 1)
        assert len(header["checks"]) == 10 and header["checks"] == prior["checks"]
        assert len(runs) == 84
        for r in runs:
            k = seed, r["mode"], r["dual"], r["round"]
            assert k not in times and r["steps"] == 768 and r["byte_diff"] == 0
            assert r["pinned"] == (not r["mode"].startswith("page"))
            assert len(r["samples"]) == 96 and 0 < r["init_ns"] < r["wall_ns"]
            assert all(w > 0 and p >= 0 for w, p in r["samples"])
            assert bool(r["marks_us"]) == (r["round"] == 6)
            times[k] = r
    for mode in MODES:
        for dual in (False, True):
            for seed in (42, 142):
                def at(i, d=dual):
                    return times[seed, mode, d, i]
                cur = [at(i) for i in range(1, 6)]
                wall = median(r["wall_ns"] for r in cur)
                serial = [at(i, False)["wall_ns"] for i in range(1, 6)]
                trace = at(6)
                copy, compute, overlap = spans(trace["marks_us"])
                bias = trace["wall_ns"]/wall-1
                if not dual:
                    assert overlap == 0
                waits, packed = zip(*(v for r in cur for v in r["samples"]))
                rows.append(dict(mode=mode, dual=int(dual), seed=seed, wall_us=wall/768000,
                                 vs_serial=median(serial)/wall,
                                 wins=sum(v > r["wall_ns"] for v, r in zip(serial, cur)),
                                 first_ms=at(0)["wall_ns"]/1e6, first_iter_ms=at(0)["init_ns"]/1e6,
                                 next_p50_us=median(waits)/1000,
                                 next_p95_us=sorted(waits)[math.ceil(.95*len(waits))-1]/1000,
                                 pack_p50_us=median(packed)/1000, bias=bias,
                                 copy_group_us=copy if abs(bias) <= .05 else "",
                                 graph_group_us=compute if abs(bias) <= .05 else "",
                                 fraction=overlap if abs(bias) <= .05 else ""))
    return rows


def summarize(data):
    for mode in MODES:
        rows = [r for r in data if r["mode"] == mode]
        a, b = [r for r in rows if r["dual"]]
        single = median(r["wall_us"] for r in rows if not r["dual"])
        dual = median([a["wall_us"], b["wall_us"]])
        yield dict(mode=mode, serial_us=single, dual_us=dual, speed=single/dual,
                   speed_a=a["vs_serial"], speed_b=b["vs_serial"],
                   wins_a=a["wins"], wins_b=b["wins"],
                   passed=int(gate([(r["vs_serial"], r["wins"]) for r in (a, b)])),
                   next_p50_us=median([a["next_p50_us"], b["next_p50_us"]]),
                   next_p95_us=median([a["next_p95_us"], b["next_p95_us"]]),
                   pack_p50_us=median([a["pack_p50_us"], b["pack_p50_us"]]))


def main(dest):
    rows = collect()
    write(dest/"runs.csv", rows)
    write(dest/"summary.csv", list(summarize(rows)))


if __name__ == "__main__":
    main(ROOT/"reports")
