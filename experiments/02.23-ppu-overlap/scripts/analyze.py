"""Attribute producer span to kernels, intra-call gaps and inter-call gaps."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent/"02.22-ppu-producer"
MODEL = run_path(str(PREV/"scripts/analyze.py"))
BASE = MODEL["BASE"]
MODES = MODEL["MODES"]
SHAPES = [(t,l) for t in (128,1024) for l in (2048,8192)]
CONSUMER = {"serial":"GGGG", "beta":"GGGG", "pairs":"CCCCGCCCCG",
            "pack":"CCCCCCCCG", "early":"CCCCCCCCG"}


def end(e):
    return e["start"]+e["us"]


def overlap(left,right):
    # Same-lane intervals are validated as disjoint before use.
    return sum(max(0.,min(end(x),end(y))-max(x["start"],y["start"]))
               for x in left for y in right)


def kind(e):
    if e["kind"] == "gpu_memcpy":
        return "C"
    assert e["kind"]=="kernel"
    if e["name"].startswith("reduction_"):
        return "R"
    assert e["name"].startswith("gemm_")
    return "G"


def split(row):
    t,l,mode = row["t"],row["l"],row["mode"]
    pattern = "GR" if (t,l)==(128,8192) else "G"
    n = len(pattern)
    consumer = CONSUMER[mode]
    size = 4*n+len(consumer)
    events = row["events"]
    assert row["calls"]==4 and len(events)==4*size and events[0]["start"]==0
    assert all(isfinite(e["us"]) and e["us"]>0 and isfinite(e["start"]) for e in events)
    assert all(x["start"]<=y["start"] for x,y in zip(events,events[1:]))
    for i in (0,1):
        lane = [e for e in events if e["lane"]==i]
        assert all(end(x)<=y["start"] for x,y in zip(lane,lane[1:]))
    for i in range(4):
        group = events[i*size:(i+1)*size]
        a,b = ([e for e in group if e["lane"]==lane] for lane in (0,1))
        assert "".join(map(kind,a))==pattern*4 and "".join(map(kind,b))==consumer
        assert b[-1] is group[-1] and a[0] is group[0]
        if i>0:
            assert end(events[i*size-1])<=a[0]["start"]
        copies = [e for e in b if kind(e)=="C"]
        if copies:
            assert [e["nbytes"] for e in copies]==[2*t*8192,2*t*4096]*4
        # Validate each actual dependency, including the final copy pair.
        release = [end(e) for e in a[n-1::n]]
        for idx,required in {"serial":[(0,3)],"beta":[(j,j) for j in range(4)],
                             "pairs":[(0,1),(5,3)],"pack":[(0,3)],
                             "early":[(2*j,j) for j in range(4)]}[mode]:
            assert b[idx]["start"]>=release[required]
        yield a,b,n


def decompose(a,b,n):
    kernels = sum(e["us"] for e in a)
    span = end(a[-1])-a[0]["start"]
    gaps = sum(a[j]["start"]-end(a[j-1]) for j in range(n,len(a),n))
    intra = sum(a[j]["start"]-end(a[j-1]) for j in range(1,len(a)) if j%n)
    assert abs(kernels+gaps+intra-span)<1e-6
    copies = [e for e in b if kind(e)=="C"]
    dw = [e for e in b if kind(e)=="G"]
    return dict(prod_us=span, active_us=kernels, between_us=gaps, within_us=intra,
                dw_us=sum(e["us"] for e in dw),copy_us=sum(e["us"] for e in copies),
                dw_overlap=overlap(a,dw), copy_overlap=overlap(a,copies),
                total_us=end(b[-1])-a[0]["start"])


def parse(path,seed):
    names=("before","pre-trace","after")
    BASE["VERIFY"](path,"SHA256SUMS",
                   {"events.jsonl","sdk.txt","compiler.txt",*(n+".csv" for n in names)})
    for snap in names:
        row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
        assert [v.strip() for v in row[:2]]==["7","ZW-M890P"]
        assert int(row[2])<1024 and float(row[4])==950
    paths={}
    for line in (path/"events.jsonl").read_text().splitlines():
        r=json.loads(line)
        t,l,mode=r["t"],r["l"],r["mode"]
        key=(t,l,mode)
        assert key not in paths and (t,l) in SHAPES and mode in MODES
        assert r["checked"]==4096*8192 and r["h"]==4096 and r["o"]==8192
        assert r["seed"]==seed and r["version"]==130000
        paths[key]=list(split(r))
    assert len(paths)==len(SHAPES)*len(MODES)
    return paths


def center(rows):
    return {k:median(x[k] for x in rows) for k in rows[0]}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs = {"a": parse(data/"measure",42),"b": parse(data/"replicate",142)}
    for name in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/name).read_bytes()==(data/"replicate"/name).read_bytes()
    with (PREV/"reports/events.csv").open() as f:
        event = {(int(x["t"]),int(x["l"]),x["mode"],x["tag"]):float(x["done"])
                 for x in csv.DictReader(f)}
    calls, summary, delta = [], [], []
    for t,l in SHAPES:
        med = {}
        for mode in MODES:
            dims = dict(t=t,l=l,mode=mode)
            for tag,run in runs.items():
                rows=[decompose(*g) for g in run[t,l,mode]]
                calls.extend(dict(**dims,tag=tag,call=i,**v) for i,v in enumerate(rows,1))
                med[tag,mode]=center(rows)
            med["both",mode]=center([med[tag,mode] for tag in runs])
            for tag in (*runs,"both"):
                v=med[tag,mode]
                summary.append(dict(**dims,tag=tag,**v,untraced_us=event[t,l,mode,tag],
                                    diff_pct=100*(v["total_us"]/event[t,l,mode,tag]-1)))
            if mode=="serial":
                continue
            for tag in (*runs,"both"):
                base=med[tag,"serial"]
                fields=("prod_us","active_us","between_us","within_us")
                diff={k:med[tag,mode][k]-base[k] for k in fields}
                significant=all(med[z,mode]["prod_us"]>1.05*med[z,"serial"]["prod_us"] for z in runs)
                delta.append(dict(**dims,tag=tag,**diff,
                                  span_increase_pct=100*diff["prod_us"]/base["prod_us"],
                                  gap_share_pct=100*diff["between_us"]/diff["prod_us"] if significant else None,
                                  residual_us=diff["prod_us"]-sum(diff[k] for k in fields[1:])))
    for name,rows in (("calls",calls),("summary",summary),("delta",delta)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
