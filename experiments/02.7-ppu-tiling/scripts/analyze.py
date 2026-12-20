"""Verify and aggregate 02.7. Requires Python 3.10+ and enabled assertions."""
import csv
import hashlib
import json
import re
from math import isfinite
from pathlib import Path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
CASES = ("1x1", "1x2", "2x2", "2x4", "4x2", "4x4", "4x8", "8x4")
SEEDS = (42, 43)
N = 4096


def verify(path, manifest, required):
    for line in (path / manifest).read_text().splitlines():
        digest, name = line.split()
        if name not in required or hashlib.sha256((path / name).read_bytes()).hexdigest() != digest:
            raise ValueError(name)
        required.remove(name)
    if required:
        raise ValueError(required)


def inspect_isa(path):
    verify(path, "ISA.sha256", {"accesses.isa"})
    counts = {}
    for line in (path / "accesses.isa").read_text().splitlines():
        match = re.search(r"_Z5reuseILi(\d+)ELi(\d+)EE", line)
        if match:
            key = "x".join(match.groups())
            assert key not in counts
            counts[key] = [0, 0]
        else:
            assert "%tid" in line and re.search(r"vmem\.(ld|st)", line)
            counts[key][int("vmem.st" in line)] += 1
    assert set(counts) == set(CASES)
    return counts


def parse_runs(path, names, seeds=SEEDS):
    runs = {}
    for seed in seeds:
        for line in (path / f"run-{seed}.jsonl").read_text().splitlines():
            x = json.loads(line)
            key = (x["kernel"], seed, x["round"])
            assert key not in runs and x["seed"] == seed
            assert x["batch"] == 2 and x["checked"] == N*N
            assert len(x["us"]) == 7 and all(isfinite(t) and t > 0 for t in x["us"])
            runs[key] = median(x["us"]) / 1000
    assert set(runs) == {(k, s, r) for k in names for s in seeds for r in range(1, 6)}
    return {k: [median(runs[k, s, r] for r in range(1, 6)) for s in seeds] for k in names}


def summarize(path, names):
    snapshots = {"before", "after", "pre-42", "pre-43", "pre-resource", "pre-trace"}
    verify(path, "SHA256SUMS", {
        *(name+".csv" for name in snapshots), "resources.csv", "compiler.txt", "sdk.txt",
        "run-42.jsonl", "run-43.jsonl", "events.jsonl", "static.txt",
    })
    for name in snapshots:
        cards = list(csv.reader((path / (name+".csv")).read_text().splitlines(), skipinitialspace=True))
        assert len(cards) == 8 and cards[7][:2] == ["7", "ZW-M890P"]
        assert int(cards[7][2]) < 1024 and float(cards[7][4]) == 950
    times = parse_runs(path, names)
    attrs = list(csv.DictReader((path / "resources.csv").read_text().splitlines()))
    assert [a["case"] for a in attrs] == list(names)
    events = [json.loads(line) for line in (path / "events.jsonl").read_text().splitlines()]
    assert len(events) == (1 + len(names))*10 and sum(e["case"] == "reg4" for e in events) == 10
    static = (path / "static.txt").read_text()
    for attr in attrs:
        k = attr["case"]
        r, c = map(int, k.split("x"))
        regs, local, blocks = (int(attr[x]) for x in ("regs", "local_B", "blocks_per_sm"))
        assert attr["occ_status"] == "0" and attr["warp"] == "32" and attr["shared_B"] == "0"
        occ = 100 * blocks * 128 / int(attr["max_threads_sm"])
        assert 0 < occ <= 100
        info = re.search(rf"Func \d+ _Z5reuseILi{r}ELi{c}EE\S+ RESOURCE INFO:.*?STACK SIZE:\d+", static, re.S)[0]
        assert f"vreg_number:{regs}\n" in info and info.endswith(f"STACK SIZE:{local}")
        assert f"private_en:{int(local > 0)}\n" in info
        trace = [e for e in events if e["case"] == k]
        grid = [128//c, 128//r, 1]
        assert len(trace) == 10
        for e in trace:
            assert e["regs"] == regs and e["grid"] == grid and e["block"] == [128, 1, 1]
            assert f"reuse<{r}, {c}>" in e["kernel"] and e["shared"] == 0 and e["us"] > 0
            assert e["occupancy"] == trace[0]["occupancy"]
        t = median(times[k])
        yield dict(tile=k, ms42=times[k][0], ms43=times[k][1], ms=t,
                   tflops=2*N**3/(t*1e9), vs_1x1=median(times["1x1"])/t,
                   vs_4x4=median(times["4x4"])/t, input_AI=16*r*c/(r+c),
                   grid="x".join(map(str, grid)), vregs=regs, blocks=blocks,
                   runtime_limit_pct=occ, trace_est_pct=trace[0]["occupancy"],
                   local_B=local, trace_ms=median(e["us"] for e in trace)/1000)


def analyze(data, out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    counts = inspect_isa(data / "isa")
    for group, cases in (("main", CASES[:6]), ("extended", CASES)):
        rows = list(summarize(data / group, cases))
        if group == "extended":
            for row in rows:
                row["isa_tid_ld"], row["isa_tid_st"] = counts[row["tile"]]
        with (out / f"{group}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    analyze(ROOT / "data", ROOT / "reports")
