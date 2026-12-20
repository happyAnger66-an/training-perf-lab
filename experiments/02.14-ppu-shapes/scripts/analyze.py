"""Verify the two independent runs and report matched BF16/FP32 throughput."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
COMMON = run_path(str(ROOT.parent / "02.7-ppu-tiling/scripts/analyze.py"))
ISA = run_path(str(ROOT.parent / "02.12-ppu-isa/scripts/analyze.py"))
AXIS = [128,256,512,1024,2048,4096,8192]
SHAPES = ([(m,4096,4096) for m in AXIS] +
          [(4096,4096,k) for k in AXIS if k!=4096])
LABELS = ("s5","p5","blas")
SEEDS = (42,43,142,143)


def parse(path, seeds, *, shapes=SHAPES, labels=LABELS, fixed_batch=None):
    snapshots = ["before","after","pre-resource", *(f"pre-{s}" for s in seeds)]
    COMMON["verify"](path, "SHA256SUMS", {
        *(s+".csv" for s in snapshots), "sdk.txt", "compiler.txt", "resources.csv",
        "isa.txt", *(f"run-{s}.jsonl" for s in seeds),
    })
    for snap in snapshots:
        with (path/(snap+".csv")).open() as f:
            cards = list(csv.reader(f, skipinitialspace=True))
        assert len(cards)==8 and cards[7][:2]==["7","ZW-M890P"]
        assert int(cards[7][2])<1024 and float(cards[7][4])==950
    with (path/"resources.csv").open() as f:
        attrs = list(csv.DictReader(f))
    assert [a["kernel"] for a in attrs] == ["s5","p5"]
    assert all([int(a[k]) for k in ("regs","local_B","static_B","blocks")] ==
               [192,0,60672,4] and int(a["blas_version"])>0 for a in attrs)
    code = ISA["parse_code"](path/"isa.txt")
    assert set(code)=={(5,), (5,4,3,0)}
    data = {}
    for seed in seeds:
        for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
            row = json.loads(line)
            m,n,k = shape = tuple(row[d] for d in "mnk")
            key = seed,shape,row["kernel"],row["round"]
            assert key not in data and row["seed"]==seed
            assert row["checked"]==m*n and row["cpu"]==257
            assert row["batch"]==(fixed_batch or max(2,min(32,2*4096*4096//(m*k))))
            assert len(row["us"])==7 and all(isfinite(x) and x>0 for x in row["us"])
            data[key] = median(row["us"])
    assert set(data)=={(seed,shape,label,r) for seed in seeds for shape in shapes
                       for label in labels for r in range(1,6)}
    return {(seed,shape,label): median(data[seed,shape,label,r] for r in range(1,6))
            for seed in seeds for shape in shapes for label in labels}


def metrics(shape, us):
    m,n,k=shape
    speed={v:2*m*n*k/us[v]/1e6 for v in LABELS}
    return dict(m=m,n=n,k=k,**{v+"_us":us[v] for v in LABELS},**speed,
                ratio=us["s5"]/us["p5"],vs_blas=us["blas"]/us["p5"])


def classify(first, repeat, ratios):
    if min(first, repeat)>1.02 and min(ratios)>1:
        return "faster"
    if max(first, repeat)<0.98 and max(ratios)<1:
        return "slower"
    return "inconclusive"


def analyze(data, out):
    if not __debug__:
        raise RuntimeError("Run without -O")
    a,b = data/"measure",data/"replicate"
    runs = parse(a,SEEDS[:2]) | parse(b,SEEDS[2:])
    for name in ("resources.csv","sdk.txt","compiler.txt","isa.txt"):
        assert (a/name).read_bytes()==(b/name).read_bytes()
    details,summary=[],[]
    for shape in SHAPES:
        rows=[dict(seed=s,**metrics(shape,{v:runs[s,shape,v] for v in LABELS})) for s in SEEDS]
        details.extend(rows)
        series=[metrics(shape,{v:median(runs[s,shape,v] for s in pair) for v in LABELS})
                for pair in (SEEDS[:2],SEEDS[2:])]
        combined=metrics(shape,{v:median(t[v+"_us"] for t in series) for v in LABELS})
        first,repeat=[t["ratio"] for t in series]
        summary.append(dict(**combined,first=first,repeat=repeat,
                            outcome=classify(first,repeat,[r["ratio"] for r in rows])))
    ISA["write"](out/"seeds.csv", details)
    ISA["write"](out/"comparison.csv", summary)


if __name__ == "__main__":
    analyze(ROOT/"data",ROOT/"reports")
