"""Attribute BF16 gradient output cost to GEMM and conversion device events."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.32-ppu-dw-rounding/scripts/analyze.py"))
BASE=M["BASE"]
MODES=("beta32","beta16","join16","scalar","vec4","vec8")
CAST={"scalar":1,"vec4":4,"vec8":8}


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
        ng=1 if m=="join16" else 4
        size=ng+int(m in CAST)
        assert len(events)==8*size
        rows=[]
        for i in range(0,len(events),size):
            group=events[i:i+size]
            dtype="BF16xBF16" if m in ("beta16","join16") else "FP32xFP32"
            assert all(e["name"].startswith("gemm_") and ("xFP32x"+dtype+"_") in e["name"] for e in group[:ng])
            if m in CAST:
                w=CAST[m]
                label="round_output(" if w==1 else f"cast_group<{w}>"
                assert label in group[-1]["name"] and group[-1]["grid"]==[h*o//(256*w),1,1]
                assert group[-1]["block"]==[256,1,1]
            gemms=sum(e["us"] for e in group[:ng])
            convert=group[-1]["us"] if m in CAST else 0
            rows.append(dict(gemm_us=gemms,cast_us=convert,sum_us=gemms+convert,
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
    with (ROOT.parent/"02.34-ppu-cast/reports/comparison.csv").open() as f:
        event={(int(r["t"]),int(r["width"])):float(r["full_us"]) for r in csv.DictReader(f)}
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
                entry["event_us"]=event.get((t,CAST.get(m))) if tag=="both" else None
                summary.append(entry)
        for tag in (*runs,"both"):
            scalar,vec,step=(point[tag,m] for m in ("scalar","vec4","beta16"))
            saved=scalar["sum_us"]-vec["sum_us"]
            diff=scalar["cast_us"]-vec["cast_us"]
            attribution.append(dict(t=t,tag=tag,gemm_delta=scalar["gemm_us"]-step["gemm_us"],
                                    cast=scalar["cast_us"],vec4_cast=vec["cast_us"],saved_sum=saved,
                                    saved_cast=diff,cast_share=diff/saved if saved>0 else None))
    for name,rows in (("calls",raw),("summary",summary),("attribution",attribution)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
