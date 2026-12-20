"""Attribute producer span to kernels, intra-call gaps and inter-call gaps."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT = Path(__file__).resolve().parents[1]
PREV = ROOT.parent/"02.42-ppu-partial-arrival"
MODEL = run_path(str(PREV/"scripts/analyze.py"))
BASE = MODEL["BASE"]
MODES = MODEL["MODES"]
SHAPES = [(t,l) for t in (128,256,1024) for l in (2048,8192)]
CONSUMER = {"serial1":"GGGG","p1":"GGGG","serial4":"GGGGF","p4":"GGGGF",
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
    if "finalize<4, false>" in e["name"]:
        assert e["grid"]==[32768,1,1] and e["block"]==[256,1,1]
        return "F"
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
    assert row["calls"]==8 and len(events)==8*size and events[0]["start"]==0
    assert all(isfinite(e["us"]) and e["us"]>0 and isfinite(e["start"]) for e in events)
    assert all(x["start"]<=y["start"] for x,y in zip(events,events[1:]))
    for i in (0,1):
        lane = [e for e in events if e["lane"]==i]
        assert all(end(x)<=y["start"] for x,y in zip(lane,lane[1:]))
    for i in range(8):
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
        for idx,required in {"serial1":[(0,3)],"serial4":[(0,3)],"p1":[(j,j) for j in range(4)],
                             "p4":[(j,j) for j in range(4)],"pack":[(0,3)],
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
    details={f"g{j+1}_us":sum(x["us"] for x in a[j*n:(j+1)*n]) for j in range(4)}
    details.update({f"before_g{j+1}":a[j*n]["start"]-end(a[j*n-1]) for j in range(1,4)})
    details.update({f"dw{j+1}_us":x["us"] for j,x in enumerate(dw)})
    for j in range(len(dw),4):
        details[f"dw{j+1}_us"]=0.
    return dict(**details,final_us=b[-1]["us"] if kind(b[-1])=="F" else 0.,
                tail_us=end(b[-1])-end(a[-1]),prod_us=span, active_us=kernels, between_us=gaps, within_us=intra,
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
        for tag in (*runs,"both"):
            base,test=med[tag,"p1"],med[tag,"p4"]
            def saving(k):
                return base[k]-test[k]
            prod=saving("prod_us")
            gaps=saving("between_us")+saving("within_us")
            passed=prod>0 and saving("tail_us")<0 and saving("total_us")>0
            delta.append(dict(t=t,l=l,tag=tag,prod_saved=prod,active_saved=saving("active_us"),
                              between_saved=saving("between_us"),within_saved=saving("within_us"),
                              gap_share=gaps/prod if prod else None,tail_extra=-saving("tail_us"),
                              final=test["final_us"],total_saved=saving("total_us"),
                              same_direction=passed,gap_dominates=prod>0 and gaps>.70*prod))
    write=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))["write"]
    for name,rows in (("calls",calls),("summary",summary),("attribution",delta)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
