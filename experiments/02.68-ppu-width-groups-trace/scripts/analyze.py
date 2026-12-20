"""Separate BF16 producer, mixed-width groups, FP32 projection and post kernels."""
import csv
import itertools
import json
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.67-ppu-dw-width-groups"
M=run_path(str(TARGET/"scripts/analyze.py"))


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    raw,summary,delta=[],[],[]
    points={}
    with (TARGET/"reports/runs.csv").open() as f:
        event={(int(r["t"]),int(r["l"]),int(r["p"]),r["tag"]):r for r in csv.DictReader(f) if r["stage"]=="full"}
    for tag,name,seed in (("a","measure",42),("b","replicate",142)):
        path=data/name
        M["BASE"]["VERIFY"](path,"SHA256SUMS",{"before.csv","after.csv","pre-trace.csv","sdk.txt","compiler.txt","events.jsonl"})
        for f in ("sdk.txt","compiler.txt"):
            assert (path/f).read_bytes()==(TARGET/"data"/name/f).read_bytes()
        for snap in ("before","pre-trace","after"):
            row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
            assert int(row[0])==7 and row[1].strip()=="ZW-M890P" and int(row[2])<1024 and float(row[4])==950
        for line in (path/"events.jsonl").read_text().splitlines():
            x=json.loads(line)
            M["check"](x)
            t,l,p,m=x["t"],x["l"],x["p"],x["mode"]
            assert x["seed"]==seed and x["calls"]==4 and (t,l,p,m,tag) not in points
            assert p in M["PARTS"] and m in M["MODES"]
            events=x["events"]
            assert len(events)%4==0 and all(dt>0 for _,_,dt in events)
            assert all(a[1]+a[2]<=b[1] for a,b in zip(events,events[1:]))
            n=len(events)//4
            up=n-4
            times=x["launches"]
            assert up>=times
            widths=x["widths"]
            jobs=widths if m=="direct" else list(dict.fromkeys(widths))
            tail=["gemm_","partial_norm<true, false>","finish_clip(","scaled_copy("]
            calls=[]
            for i in range(4):
                g=events[n*i:n*(i+1)]
                assert [r[0] for r in events[:n]]==[r[0] for r in g]
                names=[x["labels"][idx][0] for idx,_,_ in g]
                assert all(k in name for k,name in zip(tail,names[-4:]))
                assert "FP32xFP32xFP32" in names[-4]
                j=0
                reductions=[]
                singles=[]
                for width in jobs:
                    name=names[j]
                    assert name.startswith("gemm_") and "FP32xBF16xBF16" in name
                    batch=m=="groups" or (m=="hybrid" and widths.count(width)>1)
                    assert ("ktype2_" in name)==batch
                    if widths.count(width)==1:
                        singles.append(j)
                    j+=1
                    if "_splitk2_" in name:
                        assert names[j].startswith("reduction_")
                        reductions.append(j)
                        if widths.count(width)==1:
                            singles.append(j)
                        j+=1
                    else:
                        assert "_splitk0_" in name
                assert j==up
                span=g[-1][1]+g[-1][2]-g[0][1]
                cost=[r[2] for r in g]
                v=dict(reductions=up-times,reduce_us=sum(cost[q] for q in reductions),
                       single_us=sum(cost[q] for q in singles),up_us=sum(cost[:up]),down_us=cost[up],post_us=sum(cost[-3:]),
                       gap_us=span-sum(cost),span_us=span)
                calls.append(v)
                raw.append(dict(t=t,l=l,p=p,mode=m,tag=tag,call=i+1,**v))
            v={k:median(c[k] for c in calls) for k in calls[0]}
            points[t,l,p,m,tag]=dict(**v,bias=v["span_us"]/float(event[t,l,p,tag][m+"_us"])-1)
    for t,l,p in itertools.product(M["TS"],M["LS"],M["PARTS"]):
        for m in M["MODES"]:
            a,b=(points[t,l,p,m,tag] for tag in ("a","b"))
            points[t,l,p,m,"both"]={k:(a[k]+b[k])/2 for k in a}
            for tag in ("a","b","both"):
                summary.append(dict(t=t,l=l,p=p,mode=m,tag=tag,**points[t,l,p,m,tag]))
        for tag in ("a","b","both"):
            a,b,w=(points[t,l,p,m,tag] for m in ("direct","hybrid","groups"))
            delta.append(dict(t=t,l=l,p=p,tag=tag,up_saved=a["up_us"]-b["up_us"],single_saved=w["single_us"]-b["single_us"],
                              gap_saved=a["gap_us"]-b["gap_us"],span_saved=a["span_us"]-b["span_us"],
                              group_up_delta=w["up_us"]-b["up_us"],group_span_delta=w["span_us"]-b["span_us"],
                              max_bias=max(abs(points[t,l,p,m,tag]["bias"]) for m in M["MODES"])))
    for name,rows in (("calls",raw),("summary",summary),("attribution",delta)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
