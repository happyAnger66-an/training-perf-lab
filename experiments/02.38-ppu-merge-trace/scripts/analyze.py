"""Attribute the last update to overwrite, add and conversion device events."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
BASE=M["BASE"]
MODES=("direct","split","fused")
TAIL={"direct":["cast_group<4>"],"split":["sum4(","cast_group<4>"],"fused":["add_cast("]}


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
        assert (t,h,o) in M["SHAPES"] and (t,m) not in result
        events=x["events"]
        assert events[0]["start"]==0
        assert all(e["lane"]==0 and e["kind"]=="kernel" and isfinite(e["us"])
                   and e["us"]>0 and isfinite(e["start"]) for e in events)
        assert all(e["start"]+e["us"]<=f["start"] for e,f in zip(events,events[1:]))
        size=4+len(TAIL[m])
        assert len(events)==8*size
        rows=[]
        for i in range(0,len(events),size):
            group=events[i:i+size]
            assert all(e["name"].startswith("gemm_") and "xFP32xFP32xFP32_" in e["name"] for e in group[:4])
            for e,label in zip(group[4:],TAIL[m]):
                assert label in e["name"] and e["grid"]==[h*o//1024,1,1] and e["block"]==[256,1,1]
            rows.append(dict(first3_us=sum(e["us"] for e in group[:3]),fourth_us=group[3]["us"],
                             add_us=group[4]["us"] if m=="split" else 0,last_us=group[-1]["us"],
                             tail_us=sum(e["us"] for e in group[4:]),sum_us=sum(e["us"] for e in group),
                             span_us=group[-1]["start"]+group[-1]["us"]-group[0]["start"]))
        result[t,m]=rows
    assert len(result)==len(M["SHAPES"])*len(MODES)
    return result


def med(rows):
    return {k:median(x[k] for x in rows) for k in rows[0]}


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={"a":parse(data/"measure",42),"b":parse(data/"replicate",142)}
    for f in ("compiler.txt","sdk.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    with (ROOT.parent/"02.37-ppu-dw-merge/reports/comparison.csv").open() as f:
        event={(int(r["t"]),m):float(r[m+"_us"]) for r in csv.DictReader(f) for m in MODES}
    raw,summary,attribution=[],[],[]
    for t,_,_ in M["SHAPES"]:
        point={}
        for m in MODES:
            for tag,run in runs.items():
                rows=run[t,m]
                raw.extend(dict(t=t,tag=tag,mode=m,call=i,**r) for i,r in enumerate(rows,1))
                point[tag,m]=med(rows)
            point["both",m]=med([point[s,m] for s in runs])
            for tag in (*runs,"both"):
                entry=dict(t=t,tag=tag,mode=m,**point[tag,m])
                entry["event_us"]=event[t,m] if tag=="both" else None
                entry["span_error"]=entry["span_us"]/event[t,m]-1 if tag=="both" else None
                summary.append(entry)
        for tag in (*runs,"both"):
            d,s,v=(point[tag,m] for m in MODES)
            first=v["first3_us"]/d["first3_us"]-1
            saved=d["fourth_us"]-v["fourth_us"]
            extra=v["tail_us"]-d["tail_us"]
            attribution.append(dict(t=t,tag=tag,first3_change=first,fourth_saved=saved,
                                    tail_extra=extra,split_tail_saved=s["tail_us"]-v["tail_us"],
                                    total_saved=d["sum_us"]-v["sum_us"],
                                    passes=abs(first)<.03 and saved>100 and 0<extra<100))
    for name,rows in (("calls",raw),("summary",summary),("attribution",attribution)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
