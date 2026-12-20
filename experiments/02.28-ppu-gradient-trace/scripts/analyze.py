"""Reconstruct double-gradient ready times and the two-kernel tail from traces."""
import csv
import json
from math import isfinite
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
PREV=ROOT.parent/"02.27-ppu-gradient-order"
ORDER=run_path(str(PREV/"scripts/analyze.py"))
TRACE=run_path(str(ROOT.parent/"02.23-ppu-overlap/scripts/analyze.py"))
BASE,kind,end,overlap,center=(TRACE[k] for k in ("BASE","kind","end","overlap","center"))
SHAPES=[(t,l) for t,_,_,l in ORDER["M"]["SHAPES"]]
MODES=ORDER["MODES"]
PATTERNS={"head":("GGGG","XXW"),"front":("GXGGG","XW"),
          "front_fork":("GXGGGX","W"),"full":("GGGG","XW"),
          "full_fork":("GGGGX","W"),"defer":("GGGG","XXXXW")}


def classify(e):
    if kind(e)!="G":
        return kind(e)
    name=e["name"]
    if "FP32xBF16xBF16_" in name:
        return "G"
    assert "FP32xFP32xFP32_" in name
    if "_layout0x0x0x0_" in name:
        return "X"
    assert "_layout1x0x0x0_" in name
    return "W"


def calls(lane):
    result=[]
    for e in lane:
        label=classify(e)
        if label=="R":
            assert result and result[-1][0] in ("G","X") and len(result[-1][1])==1
            result[-1][1].append(e)
        elif label!="C":
            result.append((label,[e]))
    return result


def assign(events,t,mode):
    copies=[e for e in events if kind(e)=="C"]
    assert len(copies)==4 and all(e["nbytes"]==t*4096*2 for e in copies)
    consumer=copies[0]["lane"]
    assert len({e["lane"] for e in events})==2
    streams=[[e for e in events if (e["lane"]==consumer)==i] for i in (False,True)]
    assert streams[1][:4]==copies
    result={"G":[],"X":[],"W":[]}
    for lane,pattern in zip(streams,PATTERNS[mode]):
        assert all(end(a)<=b["start"] for a,b in zip(lane,lane[1:]))
        grouped=calls(lane)
        assert "".join(k for k,_ in grouped)==pattern
        for k,op in grouped:
            result[k].append(op)
    g,x,w=result["G"],result["X"],result["W"][0]
    if mode=="defer":
        assert all(ex[0]["start"]>=end(eg[-1]) for ex,eg in zip(x,g))
    else:
        assert x[0][0]["start"]>=end(g[0][-1])
    assert min(x[-1][0]["start"],w[0]["start"])>=end(g[-1][-1])
    return g,x,w,copies


def decompose(events,t,mode):
    g,x,w,copies=assign(events,t,mode)
    anchor=g[0][0]["start"]
    g1=end(g[0][-1])
    g4=end(g[3][-1])
    first=x[0]
    last=x[-1]
    finish=max(end(last[-1]),end(w[-1]))
    dx=sum(e["us"] for e in last)
    dw=sum(e["us"] for e in w)
    shared=overlap(last,w)
    tail=finish-g4
    idle=tail-dx-dw+shared
    assert idle>=-1e-6
    return dict(first_us=end(first[-1])-anchor,g1_us=g1-anchor,first_wait=first[0]["start"]-g1,
                first_span=end(first[-1])-first[0]["start"],first_kernels=len(first),
                g4_us=g4-anchor,dx_us=dx,dw_us=dw,overlap_us=shared,
                neither_us=idle,tail_us=tail,span_us=finish-anchor,
                g_reductions=sum(len(v)-1 for v in g),x_reductions=sum(len(v)-1 for v in x))


def parse(path,seed):
    names=("before","pre-trace","after")
    BASE["VERIFY"](path,"SHA256SUMS",{"events.jsonl","sdk.txt","compiler.txt",*(n+".csv" for n in names)})
    for snap in names:
        row=(path/(snap+".csv")).read_text().splitlines()[7].split(",")
        assert [v.strip() for v in row[:2]]==["7","ZW-M890P"]
        assert int(row[2])<1024 and float(row[4])==950
    results={}
    for line in (path/"events.jsonl").read_text().splitlines():
        r=json.loads(line)
        t,l,mode=r["t"],r["l"],r["mode"]
        key=t,l,mode
        assert (t,l) in SHAPES and mode in MODES and key not in results
        assert r["seed"]==seed and r["version"]==130000 and r["calls"]==4
        assert r["h"]==4096 and r["o"]==8192 and r["checked_dw"]==4096*8192 and r["checked_dx"]==4*t*4096
        es=r["events"]
        assert es[0]["start"]==0 and all(isfinite(e["us"]) and e["us"]>0 and isfinite(e["start"]) for e in es)
        assert all(a["start"]<=b["start"] for a,b in zip(es,es[1:]))
        n=len(es)//4
        assert n>0 and n*4==len(es)
        groups=[es[j:j+n] for j in range(0,len(es),n)]
        assert all(max(map(end,a))<=b[0]["start"] for a,b in zip(groups,groups[1:]))
        results[key]=groups
    assert len(results)==len(SHAPES)*len(MODES)
    return results


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={"a":parse(data/"measure",42),"b":parse(data/"replicate",142)}
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    with (PREV/"reports/events.csv").open() as f:
        event={(int(x["t"]),int(x["l"]),x["mode"],x["tag"]):float(x["total"])
               for x in csv.DictReader(f) if x["layout"]=="split"}
    raw,summary,comparison=[],[],[]
    for t,l in SHAPES:
        med={}
        for mode in MODES:
            for tag,run in runs.items():
                measures=[decompose(es,t,mode) for es in run[t,l,mode]]
                raw.extend(dict(t=t,l=l,mode=mode,tag=tag,call=i,**x) for i,x in enumerate(measures,1))
                med[tag,mode]=center(measures)
            med["both",mode]=center([med[tag,mode] for tag in runs])
            for tag in (*runs,"both"):
                v=med[tag,mode]
                summary.append(dict(t=t,l=l,mode=mode,tag=tag,**v,event_us=event[t,l,mode,tag],
                                    bias_pct=100*(v["span_us"]/event[t,l,mode,tag]-1)))
        for mode in ("front","full"):
            fork=mode+"_fork"
            a,b=med["both",mode],med["both",fork]
            gain={tag:100*(1-med[tag,fork]["tail_us"]/med[tag,mode]["tail_us"]) for tag in runs}
            comparison.append(dict(t=t,l=l,base=mode,serial_tail=a["tail_us"],fork_tail=b["tail_us"],
                                   reduction_a_pct=gain["a"],reduction_b_pct=gain["b"],
                                   stable=min(gain.values())>3,shared_us=b["overlap_us"],
                                   dx_delta=b["dx_us"]-a["dx_us"],dw_delta=b["dw_us"]-a["dw_us"],
                                   neither_delta=b["neither_us"]-a["neither_us"]))
    for name,rows in (("calls",raw),("summary",summary),("paired",comparison)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
