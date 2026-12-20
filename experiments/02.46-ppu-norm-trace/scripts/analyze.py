"""Attribute the gradient and delivery chain to actual device kernels."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.45-ppu-dw-norm"
M=run_path(str(TARGET/"scripts/analyze.py"))
PATTERN={"torch":("gemm_","reduce_kernel","elementwise_kernel"),
         "split":("gemm_","partial_norm<true, false>","finish_norm(","partial_norm<false, true>"),
         "fused":("gemm_","partial_norm<true, true>","finish_norm(")}


def stages(mode,g):
    return dict(first_us=g[1]["us"],final_us=0 if mode=="torch" else g[2]["us"],
                copy_us=0 if mode=="fused" else g[-1]["us"])


def parse(path,seed,patterns,detail):
    M["BASE"]["VERIFY"](path,"SHA256SUMS",{"before.csv","after.csv","pre-trace.csv","sdk.txt","compiler.txt","events.jsonl"})
    assert (path/"sdk.txt").read_text().splitlines()==["version: 2.2.1-184ee6","2.13.0"]
    for snap in ("before","pre-trace","after"):
        row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
        assert row[1].strip()=="ZW-M890P" and int(row[0])==7 and int(row[2])<1024 and float(row[4])==950
    runs={}
    for line in (path/"events.jsonl").read_text().splitlines():
        x=json.loads(line)
        o,m=x["o"],x["mode"]
        assert x["seed"]==seed and x["version"]==130000 and x["t"]==256 and x["h"]==4096
        assert o in M["SIZES"] and (o,m) not in runs and x["calls"]==8
        assert x["cpu"]==257 and x["checked"]==4096*o and abs(x["norm"]/x["ref"]-1)<=1e-5
        events=x["events"]
        size=len(patterns[m])
        assert len(events)==size*8 and events[0]["start"]==0
        assert all(e["lane"]==0 and e["kind"]=="kernel" and isfinite(e["us"])
                   and e["us"]>0 and isfinite(e["start"]) for e in events)
        assert all(e["start"]+e["us"]<=f["start"] for e,f in zip(events,events[1:]))
        rows=[]
        for j in range(0,len(events),size):
            g=events[j:j+size]
            assert all(label in e["name"] for label,e in zip(patterns[m],g,strict=True))
            total=sum(e["us"] for e in g)
            span=g[-1]["start"]+g[-1]["us"]-g[0]["start"]
            rows.append(dict(gemm_us=g[0]["us"],**detail(m,g),total_us=total,span_us=span,gap_us=span-total))
        runs[o,m]=rows
    assert len(runs)==len(patterns)*3
    return runs


def center(rows):
    return {k:median(x[k] for x in rows) for k in rows[0]}


def analyze(data,dest,target=TARGET,patterns=PATTERN,detail=stages):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={tag:parse(data/name,seed,patterns,detail)
          for tag,name,seed in (("a","measure",42),("b","replicate",142))}
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    with (target/"reports/comparison.csv").open() as f:
        event={int(r["o"]):r for r in csv.DictReader(f) if r["stage"]=="full" and r["dist"]=="standard"}
    raw,summary,attr=[],[],[]
    for o in M["SIZES"]:
        point={}
        for m in patterns:
            for tag,run in runs.items():
                rows=run[o,m]
                raw.extend(dict(o=o,tag=tag,mode=m,call=i,**r) for i,r in enumerate(rows,1))
                point[tag,m]=center(rows)
            point["both",m]=center([point[s,m] for s in runs])
            for tag in (*runs,"both"):
                v=point[tag,m]
                diff=v["span_us"]/float(event[o][m+"_us"])-1 if tag=="both" else None
                summary.append(dict(o=o,tag=tag,mode=m,**v,span_diff=diff))
        for tag in (*runs,"both"):
            for m in list(patterns)[:-1]:
                a,b=point[tag,m],point[tag,list(patterns)[-1]]
                saved=a["total_us"]-b["total_us"]
                elapsed=a["span_us"]-b["span_us"]
                attr.append(dict(o=o,tag=tag,base=m,sum_saved=saved,span_saved=elapsed,
                                 kernel_fraction=saved/elapsed if elapsed>0 else None))
    for name,rows in (("calls",raw),("summary",summary),("attribution",attr)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
