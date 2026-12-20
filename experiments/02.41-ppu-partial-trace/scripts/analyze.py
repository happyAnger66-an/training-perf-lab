"""Reconcile GEMM and reduction costs for FP32 and BF16 output policies."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
BASE=M["BASE"]
MODES=tuple(f"{d}_p{p}" for d in ("fp32","bf16") for p in range(1,5))
SHAPES=tuple((t,4096,o) for t in (128,256,1024) for o in (4096,8192))


def parse(path,seed):
    names=("before","pre-trace","after")
    BASE["VERIFY"](path,"SHA256SUMS",{"events.jsonl","sdk.txt","compiler.txt",*(n+".csv" for n in names)})
    for snap in names:
        row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
        assert [v.strip() for v in row[:2]]==["7","ZW-M890P"]
        assert int(row[2])<1024 and float(row[4])==950
    result={}
    for line in (path/"events.jsonl").read_text().splitlines():
        x=json.loads(line)
        t,h,o,m=(x[k] for k in ("t","h","o","mode"))
        assert x["version"]==130000 and x["seed"]==seed and x["calls"]==8
        assert x["cpu"]==257 and x["checked"]==h*o and x["policy_id"]==MODES.index(m)
        assert (t,h,o) in SHAPES and (t,o,m) not in result
        assert o==8192 or m.startswith("fp32")
        events=x["events"]
        assert events[0]["start"]==0
        assert all(e["lane"]==0 and e["kind"]=="kernel" and isfinite(e["us"])
                   and e["us"]>0 and isfinite(e["start"]) for e in events)
        assert all(e["start"]+e["us"]<=f["start"] for e,f in zip(events,events[1:]))
        p,low=int(m[-1]),m.startswith("bf16")
        size=4+int(p!=1 or low)
        assert len(events)==8*size
        rows=[]
        for i in range(0,len(events),size):
            group=events[i:i+size]
            assert all(e["name"].startswith("gemm_") and "xFP32xFP32xFP32_" in e["name"] for e in group[:4])
            if size==5:
                label="cast_group<4>" if p==1 else f"finalize<{p}, {str(low).lower()}>"
                e=group[-1]
                assert label in e["name"] and e["grid"]==[h*o//1024,1,1] and e["block"]==[256,1,1]
            parts={f"g{j+1}_us":e["us"] for j,e in enumerate(group[:4])}
            rows.append(dict(**parts,gemm_us=sum(parts.values()),tail_us=group[4]["us"] if size==5 else 0,
                             sum_us=sum(e["us"] for e in group),
                             span_us=group[-1]["start"]+group[-1]["us"]-group[0]["start"]))
        result[t,o,m]=rows
    assert len(result)==36
    return result


def med(rows):
    return {k:median(x[k] for x in rows) for k in rows[0]}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={"a":parse(data/"measure",42),"b":parse(data/"replicate",142)}
    for f in ("compiler.txt","sdk.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    event={}
    for dtype,lesson in (("fp32","02.40-ppu-dw-fp32"),("bf16","02.39-ppu-dw-partials")):
        with (ROOT.parent/lesson/"reports/comparison.csv").open() as f:
            for r in csv.DictReader(f):
                if r["dist"]=="uniform":
                    event[int(r["t"]),int(r["o"]),dtype+"_"+r["mode"]]=float(r["us"])
    raw,summary,attr=[],[],[]
    for t,_,o in SHAPES:
        point={}
        for m in (MODES if o==8192 else MODES[:4]):
            for tag,run in runs.items():
                rows=run[t,o,m]
                raw.extend(dict(t=t,o=o,tag=tag,mode=m,call=i,**r) for i,r in enumerate(rows,1))
                point[tag,m]=med(rows)
            point["both",m]=med([point[s,m] for s in runs])
            for tag in (*runs,"both"):
                entry=dict(t=t,o=o,tag=tag,mode=m,**point[tag,m])
                entry["event_us"]=event[t,o,m] if tag=="both" else None
                entry["span_error"]=entry["span_us"]/event[t,o,m]-1 if tag=="both" else None
                summary.append(entry)
        for dtype in (("fp32","bf16") if o==8192 else ("fp32",)):
            for tag in (*runs,"both"):
                a,b,c,d=(point[tag,dtype+"_p"+str(p)] for p in range(1,5))
                saved=a["gemm_us"]-b["gemm_us"]
                extra=b["tail_us"]-a["tail_us"]
                frac=extra/saved
                passes=saved>0 and (frac>.85 if dtype=="fp32" else frac<.6) and d["sum_us"]<.95*a["sum_us"]
                attr.append(dict(t=t,o=o,dtype=dtype,tag=tag,p2_gemm_saved=saved,p2_tail_extra=extra,
                                 p2_consumed=frac,p2_net=a["sum_us"]-b["sum_us"],
                                 p4_gemm_saved=a["gemm_us"]-d["gemm_us"],p4_tail_extra=d["tail_us"]-a["tail_us"],
                                 p4_net=a["sum_us"]-d["sum_us"],passes=passes))
    for name,rows in (("calls",raw),("summary",summary),("attribution",attr)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
