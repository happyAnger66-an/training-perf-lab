"""Decode dictionary-compressed kernel timelines for multi-projection clipping."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.51-ppu-dw-global-clip"
M=run_path(str(TARGET/"scripts/analyze.py"))
SCALARS=["CUDAFunctorOnSelf_add","reciprocal_kernel","AUnaryFunctor","launch_clamp"]


def pattern(p,m):
    if m in ("flat","table"):
        return (["table_partial("] if m=="table" else ["partial_norm<true, false>"],
                ["finish_clip("],["table_copy("] if m=="table" else ["scaled_copy("])
    start=["reduce_kernel"] if m=="torch" else ["partial_norm<true, false>","finish_norm("]
    final=(["reduce_kernel"] if p>1 else [])+SCALARS
    return start*p,final,["elementwise_kernel" if m=="torch" else "scaled_copy("]*p


def decode(x,stages=pattern):
    p,m=x["p"],x["mode"]
    first,control,copy=stages(p,m)
    labels=x["labels"]
    seq=["gemm_"]*p+first+control+copy
    events=x["events"]
    assert x["calls"]==4 and len(events)==len(seq)*4 and events[0][1]==0
    assert all(0<=k<len(labels) and isfinite(t) and isfinite(dt) and dt>0 for k,t,dt in events)
    assert all(a[1]+a[2]<=b[1] for a,b in zip(events,events[1:]))
    for i in range(0,len(events),len(seq)):
        g=events[i:i+len(seq)]
        assert all(expected in labels[k][0] for expected,(k,_,_) in zip(seq,g,strict=True))
        a,b=p+len(first),len(seq)-len(copy)
        def cost(rows):
            return sum(e[2] for e in rows)
        span=g[-1][1]+g[-1][2]-g[0][1]
        post=g[-1][1]+g[-1][2]-g[p][1]
        yield dict(gemm_us=cost(g[:p]),first_us=cost(g[p:a]),control_us=cost(g[a:b]),copy_us=cost(g[b:]),
                   post_kernels=len(g)-p,post_span=post,post_gap=post-cost(g[p:]),span_us=span,gap_us=span-cost(g))


def center(rows):
    return {k:median(x[k] for x in rows) for k in rows[0]}


def collect(data,target=TARGET,modes=M["MODES"],stages=pattern):
    raw,summary,points=[],[],{}
    with (target/"reports/runs.csv").open() as f:
        times={(int(r["p"]),r["tag"]):r for r in csv.DictReader(f) if r["stage"]=="full"}
    for tag,name,seed in (("a","measure",42),("b","replicate",142)):
        path=data/name
        M["BASE"]["VERIFY"](path,"SHA256SUMS",{"before.csv","after.csv","pre-trace.csv","sdk.txt","compiler.txt","events.jsonl"})
        for f in ("sdk.txt","compiler.txt"):
            assert (path/f).read_bytes()==(target/"data"/name/f).read_bytes()
        for snap in ("before","pre-trace","after"):
            r=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
            assert int(r[0])==7 and r[1].strip()=="ZW-M890P" and int(r[2])<1024 and float(r[4])==950
        for line in (path/"events.jsonl").read_text().splitlines():
            x=json.loads(line)
            p,m=x["p"],x["mode"]
            assert p in M["PARTS"] and m in modes and x["seed"]==seed and (p,m,tag) not in points
            M["check"](x)
            rows=list(decode(x,stages))
            raw.extend(dict(p=p,mode=m,tag=tag,call=i,**v) for i,v in enumerate(rows,1))
            points[p,m,tag]=center(rows)
            points[p,m,tag]["bias"]=points[p,m,tag]["span_us"]/float(times[p,tag][m+"_us"])-1
    for p in M["PARTS"]:
        for m in modes:
            points[p,m,"both"]=center([points[p,m,t] for t in ("a","b")])
            for tag in ("a","b","both"):
                summary.append(dict(p=p,mode=m,tag=tag,**points[p,m,tag]))
    return raw,summary,points


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    raw,summary,points=collect(data)
    results=[]
    for p in M["PARTS"]:
        for tag in ("a","b","both"):
            flat,table,loop=(points[p,m,tag] for m in ("flat","table","loop"))
            diff=table["span_us"]-flat["span_us"]
            extra=[table[k]-flat[k] for k in ("first_us","copy_us")]
            bias=max(abs(table["bias"]),abs(flat["bias"]))
            saved=loop["post_span"]-table["post_span"]
            gap=loop["post_gap"]-table["post_gap"]
            results.append(dict(p=p,tag=tag,table_extra=diff,first_extra=extra[0],copy_extra=extra[1],
                                share=sum(extra)/diff if diff>0 else None,max_bias=bias,
                                passes=diff>0 and sum(extra)>.8*diff and bias<=.05,
                                vs_loop_post_saved=saved,gap_saved=gap,gap_share=gap/saved if saved>0 else None))
    for name,rows in (("calls",raw),("summary",summary),("attribution",results)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
