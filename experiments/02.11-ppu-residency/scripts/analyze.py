"""Rebuild the matched-launch study using verified 02.11 device timings."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
COMMON = run_path(str(ROOT.parent / "02.7-ppu-tiling/scripts/analyze.py"))
EXTRA = dict(s3=0, s3eq=10496, s4=0, s5=0, s5mid=2304, s5eq=20992,
             s6=0, s6lo=2560, s6hi=2816, s6eq=18688, s7=0)


def analyze(data, dest):
    if not __debug__:
        raise RuntimeError("Run without -O")
    snapshots = ["before", "after", "pre-resource", "pre-42", "pre-43", "pre-trace"]
    COMMON["verify"](data, "SHA256SUMS", {
        *(s + ".csv" for s in snapshots), "sdk.txt", "compiler.txt", "resources.csv",
        "events.jsonl", "run-42.jsonl", "run-43.jsonl",
    })
    for name in snapshots:
        with (data / (name+".csv")).open() as f:
            cards = list(csv.reader(f, skipinitialspace=True))
        assert len(cards) == 8 and cards[7][:2] == ["7", "ZW-M890P"]
        assert int(cards[7][2]) < 1024 and float(cards[7][4]) == 950
    times = COMMON["parse_runs"](data, EXTRA)
    events = [json.loads(line) for line in (data/"events.jsonl").read_text().splitlines()]
    assert len(events) == (len(EXTRA)+1)*10
    assert sum(e["case"] == "reg4" for e in events) == 10
    with (data/"resources.csv").open() as f:
        attrs = list(csv.DictReader(f))
    assert [a["case"] for a in attrs] == list(EXTRA)
    by_depth, rows = {}, []
    for attr in attrs:
        key = attr["case"]
        d, regs, local, static, extra, blocks, threads, sms = (
            int(attr[k]) for k in ("depth", "regs", "local_B", "static_B",
                                   "extra_B", "blocks", "max_threads_sm", "sm_count"))
        assert d == int(key[1]) and extra == EXTRA[key] and threads == 2048 and sms == 39
        assert blocks > 0 and static >= d*10496
        assert by_depth.setdefault(d, (regs, local, static)) == (regs, local, static)
        trace = [e for e in events if e["case"] == key]
        assert len(trace) == 10
        for event in trace:
            assert f"ring<{d}>" in event["kernel"]
            assert event["grid"] == [32, 32, 1] and event["block"] == [128, 1, 1]
            assert event["regs"] == regs and event["shared"] == static + extra
            assert isfinite(event["us"]) and event["us"] > 0
        ms = median(times[key])
        rows.append(dict(case=key, static_B=static, extra_B=extra, total_B=static+extra,
                         blocks=blocks, limit_pct=blocks*12800/threads, regs=regs, local_B=local,
                         ms42=times[key][0], ms43=times[key][1], ms=ms,
                         tflops=2*4096**3/(ms*1e9), ratio=median(times[key[:2]])/ms,
                         trace_ms=median(e["us"] for e in trace)/1000))
    with dest.open("w", newline="") as f:
        writer = csv.DictWriter(f, rows[0], lineterminator="\n")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: round(v, 8) if isinstance(v, float) else v for k, v in row.items()})


if __name__ == "__main__":
    out = ROOT / "reports/summary.csv"
    analyze(ROOT / "data", out)
    with out.open() as f:
        ms = {row["case"]: float(row["ms"]) for row in csv.DictReader(f)}
    for a, b in [("s3","s3eq"), ("s3eq","s4"), ("s5","s5eq"), ("s6","s7"),
                 ("s6lo","s6hi"), ("s6","s6eq"), ("s6eq","s7")]:
        print(f"{a} -> {b}: {ms[a]/ms[b]-1:+.2%} TFLOP/s, {1000*(ms[b]-ms[a]):+.2f} us")
    print("Matched reservation / observed gap:", (ms["s6eq"]-ms["s6"])/(ms["s7"]-ms["s6"]))
