"""Check the independent traces against fixed inputs and unprofiled paired builds."""
import csv
from pathlib import Path
import json
from statistics import median
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.85-ppu-clip-scatter"
M=run_path(str(TARGET/"scripts/analyze.py"))
NATIVE=["FillFunctor","multi_tensor_apply_kernel","lpnorm_cleanup","memcpy","AbsFunctor",
        "CUDAFunctorOnSelf_add","reciprocal_kernel_cuda","AUnaryFunctor","launch_clamp_scalar",
        "multi_tensor_apply_kernel"]
PART="partial_norm<true, false>"
END="finish_clip("
APPLY="apply_inplace<false>"
SINGLE=["NormTwoOps",*NATIVE[3:-1],"BinaryFunctor"]
def signature(c,m):
    if m=="bucket":
        return SINGLE,1,1
    if m=="pack":
        return [PART,END,APPLY],1,1
    if m=="direct":
        return ["row_partial",END,"row_apply"],1,1
    p=int(c[1:])
    merge=NATIVE[3:5] if p==1 else ["CatArrayBatche"]*(2 if p==256 else 1)+["NormTwoOps"]
    first,last=(NATIVE[:3],NATIVE[-1:]) if m=="native" else (["NormTwoOps"]*p,["BinaryFunctor"]*p)
    return first+merge+NATIVE[5:-1]+last,len(first),len(last)


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    with (TARGET/"reports/runs.csv").open() as f:
        event={(x["case"],x["stage"],x["tag"]):x for x in csv.DictReader(f)}
    raw,summary,totals=[],[],[]
    points={}
    for tag,name,seed in (("a","measure",42),("b","replicate",142)):
        path=data/name
        M["BASE"]["VERIFY"](path,"SHA256SUMS",{"before.csv","after.csv","pre-trace.csv","sdk.txt","compiler.txt","events.jsonl"})
        for f in ("sdk.txt","compiler.txt"):
            assert (path/f).read_bytes()==(TARGET/"data"/name/f).read_bytes()
        for snap in ("before","pre-trace","after"):
            row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
            assert int(row[0])==7 and row[1].strip()=="ZW-M890P" and int(row[2])<1024 and float(row[4])==950
        rows=map(json.loads,(TARGET/"data"/name/f"run-{seed}.jsonl").read_text().splitlines())
        ref={(v["case"],v["mode"],v["stage"]):M["check"](v) for v in rows if v["round"]==1}
        for line in (path/"events.jsonl").read_text().splitlines():
            x=json.loads(line)
            c,m,s=x["case"],x["mode"],x["stage"]
            assert x["seed"]==seed and s==M["stages"](c)[0] and x["calls"]==4
            assert (c,m,tag) not in points and M["check"](x)==ref[c,m,s]
            ops,norm,output=signature(c,m)
            packed=m in ("bucket","pack")
            scatter="move_rows<false>"
            seq=[scatter]+(["move_rows<true>"]+ops+[scatter] if packed else ops)
            n=len(seq)
            events=x["events"]
            assert len(events)==4*n and all(dt>0 for _,_,dt in events)
            assert all(a[1]+a[2]<=b[1] for a,b in zip(events,events[1:]))
            calls=[]
            for i in range(4):
                g=events[i*n:(i+1)*n]
                labels=[x["labels"][idx] for idx,_,_ in g]
                assert all(k in v[0] for k,v in zip(seq,labels))
                # Every call begins with restoring the unscaled gradients.
                times=[r[2] for r in g[1:]]
                span=g[-1][1]+g[-1][2]-g[1][1]
                body=times[1:-1] if packed else times
                v=dict(events=n-1,restore_us=g[0][2],first_us=sum(body[:norm]),
                       scalar_us=sum(body[norm:-output]),write_us=sum(body[-output:]),
                       gather_us=times[0] if packed else 0,scatter_us=times[-1] if packed else 0,
                       gap_us=span-sum(times),span_us=span)
                raw.append(dict(case=c,mode=m,stage=s,tag=tag,call=i+1,**v))
                calls.append(v)
            v={k:median(y[k] for y in calls) for k in calls[0]}
            points[c,m,tag]=dict(**v,bias=v["span_us"]/float(event[c,s,tag][m+"_us"])-1)
    for c in M["CASES"]:
        for m in M["MODES"]:
            a,b=(points[c,m,tag] for tag in ("a","b"))
            points[c,m,"both"]={k:(a[k]+b[k])/2 for k in a}
            for tag in ("a","b","both"):
                summary.append(dict(case=c,mode=m,tag=tag,flag=int(abs(points[c,m,tag]["bias"])>.05),**points[c,m,tag]))
        for tag in ("a","b","both"):
            base=points[c,M["MODES"][0],tag]
            for m in M["MODES"][1:]:
                v=points[c,m,tag]
                totals.append(dict(case=c,mode=m,tag=tag,
                                   **{k:v[k]-base[k] for k in v if k!="bias"},
                                   max_bias=max(abs(base["bias"]),abs(v["bias"]))))
    for name,rows in (("calls",raw),("summary",summary),("attribution",totals)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
