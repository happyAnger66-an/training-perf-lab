"""Replay the 02.8 timings and check resources, instruction order and traces."""
import csv
import json
import re
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
COMMON = run_path(str(ROOT.parent / "02.7-ppu-tiling/scripts/analyze.py"))
CASES = ("direct", "scalar", "vec", "pad8", "pad16", "early", "early8",
         "scalar_loop", "a8", "b8")
PADS = {"pad8": (8,8), "pad16": (16,16), "early8": (8,8), "a8": (8,0), "b8": (0,8)}


def inputs(key, extra):
    pa, pb = PADS.get(key, (0, 0))
    width = 1 if key.startswith("scalar") else 8
    early = key.startswith("early")
    unroll = 1 if key == "scalar_loop" else 16 // width
    suffix = f"Li{pb}ELi{unroll}E" if extra else ""
    prefix = f"_Z6stagedILi{width}ELi{pa}ELb{int(early)}E{suffix}E"
    return ("_Z5reuseILi4ELi4EE" if key == "direct" else prefix,
            0 if key == "direct" else 2 * (128*(16+pa)+16*(128+pb)))


def summarize(path, extra):
    keys = CASES if extra else CASES[:7]
    snapshots = {"before", "after", "pre-42", "pre-43", "pre-resource", "pre-trace"}
    files = {"resources.csv", "compiler.txt", "sdk.txt", "events.jsonl", "opcodes.txt",
             "static.txt", "run-42.jsonl", "run-43.jsonl", *(s+".csv" for s in snapshots)}
    if extra:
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
        prefix, shared = inputs(key, extra)
        regs, local = int(attr["regs"]), int(attr["local_B"])
        assert int(attr["shared_B"]) == shared and attr["occ_status"] == "0"
        info = re.search(rf"Func \d+ {prefix}\S+ RESOURCE INFO:.*?STACK SIZE:\d+", static, re.S)[0]
        assert f"vreg_number:{regs}\n" in info and info.endswith(f"STACK SIZE:{local}")
        trace = [e for e in events if e["case"] == key]
        assert len(trace) == 10
        for e in trace:
            assert e["regs"] == regs and e["shared"] == shared and e["us"] > 0
            assert e["block"] == [128,1,1] and e["grid"] == [32,32,1]
        ops = {op: int(n) for n, name, op in counts if name.startswith(prefix)}
        barriers = ops.get("s.blksyn.defer", 0)
        wide = sum(n for op, n in ops.items() if op.startswith("vmem.ld.b32x4"))
        assert barriers == (0 if key == "direct" else 2)
        if key not in ("direct", "scalar", "scalar_loop"):
            assert wide == 4 and ops["tsm.st.b32x4"] == 4
        ms = median(runs[key])
        yield dict(case=key, ms42=runs[key][0], ms43=runs[key][1], ms=ms,
                   tflops=2*4096**3/(ms*1e9), vs_direct=median(runs["direct"])/ms,
                   vs_vec=median(runs["vec"])/ms, vregs=regs, local_B=local, shared_B=shared,
                   limit_pct=int(attr["blocks_per_sm"])*12800/int(attr["max_threads_sm"]),
                   trace_ms=median(e["us"] for e in trace)/1000,
                   barriers=barriers, ld_b16=sum(n for op,n in ops.items() if op.startswith("vmem.ld.b16")), ld_128bit=wide)


def analyze(data, out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    for name in ("main", "extra"):
        rows = list(summarize(data/name, name == "extra"))
        with (out/f"{name}.csv").open("w", newline="") as f:
            writer = csv.DictWriter(f, rows[0], lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow({k: round(v, 6) if isinstance(v, float) else v for k,v in row.items()})
    COMMON["verify"](data/"isa", "SHA256ISA", {"fingerprint.csv"})
    with (data/"isa/fingerprint.csv").open() as f:
        fingerprints = list(csv.DictReader(f))
    order = [x.split() for x in (data/"extra/order.txt").read_text().splitlines()]
    with (out/"barriers.csv").open("w", newline="") as f:
        w = csv.writer(f, lineterminator="\n")
        w.writerow(["case","bytes","sha256","shared_reads_before_2nd","mma_before_2nd","mma_after_2nd"])
        for key in CASES[1:]:
            prefix, _ = inputs(key, True)
            [record] = [x for x in fingerprints if x["symbol"].startswith(prefix)]
            seq = [op for sym, op in order if sym.startswith(prefix)]
            first, second = [i for i, op in enumerate(seq) if op.startswith("s.blksyn")]
            reads = [i for i, op in enumerate(seq) if op.startswith("tsm.ld")]
            assert len(reads) == 32 and first < min(reads) <= max(reads) < second
            mma = [i for i, op in enumerate(seq) if op.startswith("v.mma")]
            assert len(mma) == 16
            w.writerow([key,record["bytes"],record["sha256"],len(reads),
                        sum(i < second for i in mma),sum(i > second for i in mma)])


if __name__ == "__main__":
    analyze(ROOT / "data", ROOT / "reports")
