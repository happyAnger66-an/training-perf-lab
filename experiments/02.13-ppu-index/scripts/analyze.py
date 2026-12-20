"""Compare each depth to its own original ring and the same-run five-stage ring."""
import csv
import json
from collections import Counter
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
ISA = run_path(str(ROOT.parent/"02.12-ppu-isa/scripts/analyze.py"))
COMMON = ISA["COMMON"]


def summarize(data, seeds, dest):
    snaps = ["before","after","pre-trace","pre-resource",*(f"pre-{s}" for s in seeds)]
    COMMON["verify"](data, "SHA256SUMS", {
        *(s+".csv" for s in snaps), "sdk.txt","compiler.txt","resources.csv",
        "events.jsonl",*(f"run-{s}.jsonl" for s in seeds),"isa.txt",
    })
    for name in snaps:
        with (data/(name+".csv")).open() as f:
            cards = list(csv.reader(f, skipinitialspace=True))
        assert len(cards)==8 and cards[7][:2] == ["7","ZW-M890P"]
        assert int(cards[7][2]) < 1024 and float(cards[7][4]) == 950
    cases = {f"{label}{s}":(s,s-1,s-2,i) for s in (4,5,6)
             for label,i in [("s",0),("p",0),("roll",1),("prev",3)]}
    times = COMMON["parse_runs"](data, cases, seeds)
    events = [json.loads(line) for line in (data/"events.jsonl").read_text().splitlines()]
    assert len(events)==130 and sum(e["case"]=="reg4" for e in events)==10
    with (data/"resources.csv").open() as f:
        attrs = list(csv.DictReader(f))
    assert [a["case"] for a in attrs] == list(cases)
    code = ISA["parse_code"](data/"isa.txt")
    rows = []
    for a in attrs:
        key=a["case"]
        params=tuple(int(a[k]) for k in ("slots","distance","keep","index"))
        assert cases[key] == params
        slots,distance,keep,index=params
        old=key.startswith("s")
        symbol=(slots,) if old else params
        func=("ring" if old else "probe")+"<"+", ".join(map(str,symbol))+">"
        lines=code[symbol]
        assert sum("v.mma." in line for line in lines)==16
        assert sum("vmem.acp.commit.grp" in line for line in lines)==distance
        assert any(f"s.wait commit_group({keep})" in line for line in lines)
        regs,local,static,extra,blocks,threads,sms=(
            int(a[k]) for k in ("regs","local_B","static_B","extra_B","blocks",
                                "max_threads_sm","sm_count"))
        assert threads==2048 and sms==39 and blocks>0 and extra==0 and static>=slots*10496
        trace=[e for e in events if e["case"]==key]
        assert len(trace)==10
        for e in trace:
            assert func in e["kernel"] and e["grid"]==[32,32,1] and e["block"]==[128,1,1]
            assert e["regs"]==regs and e["shared"]==static and isfinite(e["us"]) and e["us"]>0
        ms=median(times[key])
        rows.append(dict(case=key, **{f"ms{s}":t for s,t in zip(seeds,times[key])}, ms=ms,
                         tflops=2*4096**3/(ms*1e9), vs_ring=median(times[f"s{slots}"])/ms,
                         vs_template=median(times[f"p{slots}"])/ms, vs_s5=median(times["s5"])/ms,
                         trace_ms=median(e["us"] for e in trace)/1000, regs=regs,
                         local_B=local, total_B=static, blocks=blocks))
    ISA["write"](dest,rows)


def analyze(root, dest):
    if not __debug__:
        raise RuntimeError("Run without -O")
    a,b = root/"data/measure",root/"data/replicate"
    summarize(a,(42,43),dest/"summary.csv")
    summarize(b,(142,143),dest/"repeat.csv")
    code = ISA["parse_code"](a/"isa.txt")
    orig, probe = code[5,], code[5,4,3,0]
    assert len(orig) == len(probe) == 847
    assert Counter(x.split()[1] for x in orig) == Counter(x.split()[1] for x in probe)
    for region, start, stop, expected in [("all",0,0xffff,138), ("loop",0xaf0,0x1020,19)]:
        pairs = [(x,y) for x,y in zip(orig,probe) if start<=int(x.split()[0],16)<=stop]
        assert all(x.split()[0] == y.split()[0] for x,y in pairs)
        assert sum(x.split()[1]!=y.split()[1] for x,y in pairs) == expected, region
    assert (a/"isa.txt").read_bytes() == (b/"isa.txt").read_bytes()


if __name__ == "__main__":
    analyze(ROOT, ROOT/"reports")
