"""Check the independent traces against fixed inputs and unprofiled paired builds."""
import csv
from pathlib import Path
import json
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TARGET=ROOT.parent/"02.215-ppu-train-adam-pair-reverse"
M=run_path(str(TARGET/"scripts/analyze.py"))
FWD="dtypeBF16xBF16xFP32xBF16xBF16"
DW="dtypeBF16xBF16xFP32xFP32xFP32"


def analyze(data,dest,target=TARGET):
    M=run_path(str(target/"scripts/analyze.py"))
    signatures={}
    grids=[]
    if not __debug__:
        raise RuntimeError("assertions required")
    with (target/"reports/runs.csv").open() as f:
        event={(x["case"],x["tag"]):x for x in csv.DictReader(f) if x["clock"]=="event"}
    raw,summary,totals=[],[],[]
    points={}
    for tag,name,seed in (("a","measure",42),("b","replicate",142)):
        path=data/name
        M["BASE"]["VERIFY"](path,"SHA256SUMS",{"before.csv","after.csv","pre-trace.csv","sdk.txt","compiler.txt","events.jsonl"})
        for f in ("sdk.txt","compiler.txt"):
            assert (path/f).read_bytes()==(target/"data"/name/f).read_bytes()
        for snap in ("before","pre-trace","after"):
            row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
            assert int(row[0])==7 and row[1].strip()=="ZW-M890P" and int(row[2])<1024 and float(row[4])==950
        rows=map(json.loads,(target/"data"/name/f"run-{seed}.jsonl").read_text().splitlines())
        ref={(v["case"],v["mode"]):M["check"](v["case"],M["LAST"],v["checks"][-1]) for v in rows if v["round"]==1}
        for line in (path/"events.jsonl").read_text().splitlines():
            x=json.loads(line)
            c,m=x["case"],x["mode"]
            assert x["seed"]==seed and x["calls"]==M["LAST"] and (c,m,tag) not in points
            assert all(x[k]==ref[c,m][k] for k in ("step","train","test"))
            assert m=="lt"
            events=x["events"]
            assert all(dt>0 for _,_,dt in events)
            assert all(a[1]+a[2]<=b[1] for a,b in zip(events,events[1:]))
            calls=[]
            pos=0
            policy=M["shape"](c)[1]
            for i in range(M["LAST"]):
                j=i%8
                t=M["TIMES"][j]
                r,kind=M["routing"](t,policy)
                first=[x["labels"][idx] for idx,_,_ in events[pos:pos+10]]
                fr=int("reduction_dtypeFP32xBF16xBF16" in first[1][0])
                dr=int("reduction_dtypeFP32xFP32xFP32" in first[2+fr][0])
                dx_start=2+fr+dr
                xr=int("reduction_dtypeFP32xBF16xBF16" in first[dx_start+1][0])
                fwd=[FWD]+["reduction_dtypeFP32xBF16xBF16"]*fr
                dw=[DW]+["reduction_dtypeFP32xFP32xFP32"]*dr
                dx=[FWD]+["reduction_dtypeFP32xBF16xBF16"]*xr
                norm_name=f"last_outer<{r}, {kind}>" if r else "partial_norm<true, false>"
                cap=M["LIMITS"][policy]
                finish="finish_step<true>" if cap==256 else f"wide_finish<{cap}>"
                seq=fwd+dw+dx+[norm_name,finish,"decay_weights"]
                n=len(seq)
                labels=first[:n]
                assert len(labels)==n and all(k in v[0] for k,v in zip(seq,labels))
                assert signatures.setdefault((c,j),labels)==labels
                if i<8:
                    def grid(index):
                        return "x".join(map(str,labels[index][1]))
                    grids.append(dict(case=c,tag=tag,slot=j,t=t,k=t-r,kind=kind,
                                      fwd=grid(0),dw=grid(1+fr),dx=grid(dx_start),
                                      fwd_reduce=fr,dw_reduce=dr,dx_reduce=xr,norm_grid=grid(n-3)))
                g=events[pos:pos+n]
                pos+=n
                times=[v[2] for v in g]
                end=events[pos][1] if i<M["LAST"]-1 else g[-1][1]+g[-1][2]
                span=end-g[0][1]
                split=len(fwd)
                v=dict(events=n,fwd_us=sum(times[:split]),
                       fwd_reduce_us=times[split-1] if fr else 0,
                       dw_reduce_us=times[-4-len(dx)] if dr else 0,
                       dw_us=sum(times[split:-3-len(dx)]),dx_us=sum(times[-3-len(dx):-3]),partial_us=times[-3],finish_us=times[-2],adam_us=times[-1],
                       gap_us=span-sum(times),span_us=span)
                raw.append(dict(case=c,tag=tag,call=i+1,slot=j,t=t,k=t-r,kind=kind,**v))
                calls.append(v)
            assert pos==len(events)
            v={k:sum(y[k] for y in calls)/M["LAST"] for k in calls[0]}
            assert abs(v["span_us"]*M["LAST"]-(events[-1][1]+events[-1][2]-events[0][1]))<1e-5
            points[c,m,tag]=dict(**v,bias=v["span_us"]/float(event[c,str(seed)]["us"])-1)
    for c in M["CASES"]:
        a,b=(points[c,"lt",tag] for tag in ("a","b"))
        points[c,"lt","both"]={k:(a[k]+b[k])/2 for k in a}
    for c in M["CASES"]:
        for tag in ("a","b","both"):
            v=points[c,"lt",tag]
            summary.append(dict(case=c,tag=tag,flag=int(abs(v["bias"])>.05),**v))
            base=points[M["baseline"](c),"lt",tag]
            totals.append(dict(case=c,tag=tag,**{k:v[k]-base[k] for k in v if k!="bias"},
                               max_bias=max(abs(base["bias"]),abs(v["bias"]))))
    assert len(points)==3*len(M["CASES"])
    for c in M["CASES"]:
        base=M["baseline"](c)
        for j in range(8):
            a,b=signatures[c,j],signatures[base,j]
            assert a[0]==b[0] and a[-4]==b[-4] and a[-1]==b[-1] and a[-2][1:]==b[-2][1:]
    for name,rows in (("grids",grids),("calls",raw),("summary",summary),("attribution",totals)):
        M["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
