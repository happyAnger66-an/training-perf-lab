"""Replay the 02.10 timings, check resource reports and correlate traces."""
import csv
import json
import re
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
COMMON = run_path(str(ROOT.parent / "02.7-ppu-tiling/scripts/analyze.py"))
SYMBOL = {"single":"_Z6stagedILi8ELi8ELb0E", "bound":"_Z7bounded",
          **{f"s{s}": f"_Z4ringILi{s}EE" for s in range(1,9)}}
GROUPS = {"sweep": 8}


def summarize(path, size):
    keys = tuple(SYMBOL)[:size]
    snapshots = {"before", "after", "pre-42", "pre-43", "pre-resource", "pre-trace"}
    files = {"resources.csv", "compiler.txt", "sdk.txt", "events.jsonl", "opcodes.txt",
             "static.txt", "run-42.jsonl", "run-43.jsonl", *(s+".csv" for s in snapshots)}
    files.add("order.txt")
    COMMON["verify"](path, "SHA256SUMS", files)
    for s in snapshots:
        cards = list(csv.reader((path/(s+".csv")).read_text().splitlines(), skipinitialspace=True))
        assert len(cards) == 8 and cards[7][:2] == ["7", "ZW-M890P"]
        assert float(cards[7][4]) == 950 and int(cards[7][2]) < 1024
    runs = COMMON["parse_runs"](path, keys)
    resources = list(csv.DictReader((path/"resources.csv").read_text().splitlines()))
    assert tuple(x["case"] for x in resources) == keys
    events = [json.loads(x) for x in (path/"events.jsonl").read_text().splitlines()]
    assert len(events) == 10 * (1 + len(keys))
    assert sum(e["case"] == "reg4" for e in events) == 10
    static = (path/"static.txt").read_text()
    counts = [line.split() for line in (path/"opcodes.txt").read_text().splitlines()]
    for attr in resources:
        key = attr["case"]
        prefix, shared = SYMBOL[key], int(attr["shared_B"])
        regs, local = int(attr["regs"]), int(attr["local_B"])
        depth = int(key[1:]) if key.startswith("s") and key[1:].isdigit() else (1 if key=="single" else 2)
        assert shared >= 10496*depth and attr["occ_status"] == "0"
        info = re.search(rf"Func \d+ {prefix}\S+ RESOURCE INFO:.*?STACK SIZE:\d+", static, re.S)[0]
        assert f"vreg_number:{regs}\n" in info and info.endswith(f"STACK SIZE:{local}")
        trace = [e for e in events if e["case"] == key]
        assert len(trace) == 10
        for e in trace:
            assert e["regs"] == regs and e["shared"] == shared and e["us"] > 0
            assert e["block"] == [128,1,1] and e["grid"] == [32,32,1]
        ops = {op: int(n) for n, name, op in counts if name.startswith(prefix)}
        copies = sum(n for op, n in ops.items() if op.startswith("vmem.ld.tsm.b32x4"))
        commits = ops.get("vmem.acp.commit.grp", 0)
        if key != "single":
            assert copies > 0 and commits > 0
        assert ops["s.blksyn.defer"] >= 1
        ms = median(runs[key])
        yield dict(case=key, ms42=runs[key][0], ms43=runs[key][1], ms=ms,
                   tflops=2*4096**3/(ms*1e9), vs_single=median(runs["single"])/ms,
                   vs_bound=median(runs["bound"])/ms, vs_s2=median(runs["s2"])/ms,
                   declared_B=10496*depth,
                   vregs=regs, local_B=local, shared_B=shared, blocks=int(attr["blocks_per_sm"]),
                   limit_pct=int(attr["blocks_per_sm"])*12800/int(attr["max_threads_sm"]),
                   trace_ms=median(e["us"] for e in trace)/1000,
                   direct_copies=copies, commits=commits)


def analyze(data, out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    groups = dict(GROUPS)
    if (data/"extend"/"SHA256SUMS").exists():
        groups["extend"] = 10
    for group, size in groups.items():
        rows = list(summarize(data/group, size))
        with (out/f"{group}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(v, 6) if isinstance(v,float) else v for k,v in row.items()})


if __name__ == "__main__":
    analyze(ROOT / "data", ROOT / "reports")
