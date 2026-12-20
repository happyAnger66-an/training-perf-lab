"""Pair event and kernel milestones within the exact same execution."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TRACE=run_path(str(ROOT.parent/"02.28-ppu-gradient-trace/scripts/analyze.py"))
BASE,SHAPES,center,end,assign=(TRACE[k] for k in ("BASE","SHAPES","center","end","assign"))
SHAPES=((256,2048),(1024,2048),(1024,8192))
MODES=tuple(a+"_"+b for a in ("head","front") for b in ("plain","mark","wait"))


def compare(events,t,mode,before,during,after):
    policy,marker=mode.split("_")
    relu=[e for e in events if e.get("name","").startswith("relu_grad")]
    assert len(relu)==2
    g,x,w,copies=assign([e for e in events if e not in relu],t,policy)
    first,tail=relu
    assert first["start"]>=end(x[0][-1]) and tail["start"]>=end(x[1][-1])
    assert end(tail)<=w[0]["start"] and tail["lane"]==w[0]["lane"]
    assert (first["lane"]==x[0][0]["lane"])==(marker!="wait")
    if marker=="wait":
        assert first["lane"] not in {w[0]["lane"],g[0][0]["lane"]}
    if policy=="front" and marker!="wait":
        assert end(first)<=g[1][0]["start"]
    for v in (before,during,after):
        assert len(v)==5 and all(isfinite(a) for a in v)
        g1,g4,dx,used,dw=v
        assert 0<g1<g4<dw and g1<used
        assert dx==-1 if marker=="plain" else g1<dx<used
    return dict(relu_minus_g2=first["start"]-g[1][0]["start"],launch_gap=first["start"]-end(x[0][-1]),relu_us=first["us"],
                g1_to_use=end(first)-end(g[0][-1]),event_use=during[3]-during[0],
                use_gap=during[3]-during[0]-(end(first)-end(g[0][-1])),
                g1_to_start=first["start"]-end(g[0][-1]),
                before_us=max(before[3:]),during_us=max(during[3:]),after_us=max(after[3:]),
                untraced_us=(max(before[3:])+max(after[3:]))/2,
                total_trace_us=max(end(w[-1]),end(first))-g[0][0]["start"])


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
        assert r["seed"]==seed and r["version"]==130000 and r["calls"]==8
        assert r["h"]==4096 and r["o"]==8192 and r["checked_dw"]==4096*8192 and r["checked_dx"]==4*t*4096
        assert r["policy_id"]==MODES.index(mode) and r["checked_dz"]==r["checked_dx"]
        es=r["events"]
        assert es[0]["start"]==0 and all(isfinite(e["us"]) and e["us"]>0 and isfinite(e["start"]) for e in es)
        assert all(a["start"]<=b["start"] for a,b in zip(es,es[1:]))
        n=len(es)//8
        assert n>0 and n*8==len(es)
        groups=[es[j:j+n] for j in range(0,len(es),n)]
        assert all(max(map(end,a))<=b[0]["start"] for a,b in zip(groups,groups[1:]))
        results[key]=[compare(es,t,mode,a,b,c) for es,a,b,c in
                      zip(groups,r["before"],r["during"],r["after"],strict=True)]
    assert len(results)==len(SHAPES)*len(MODES)
    return results


def gate(a,b):
    if min(a,b)>10:
        return "later"
    if max(a,b)<-10:
        return "earlier"
    return "inconclusive"


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={"a":parse(data/"measure",42),"b":parse(data/"replicate",142)}
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,summary,comparison=[],[],[]
    for t,l in SHAPES:
        for mode in MODES:
            med={}
            dims=dict(t=t,l=l,mode=mode)
            for tag,run in runs.items():
                measures=run[t,l,mode]
                raw.extend(dict(**dims,tag=tag,call=i,**x) for i,x in enumerate(measures,1))
                med[tag]=center(measures)
                summary.append(dict(**dims,tag=tag,**med[tag]))
            row=dict(**dims,**center(list(med.values())))
            if mode.endswith("plain"):
                control=med
            for name in ("launch_gap","g1_to_use","untraced_us"):
                delta=[med[s][name]-control[s][name] for s in runs]
                row[name+"_gate"]=gate(*delta)
            comparison.append(row)
    for name,rows in (("calls",raw),("builds",summary),("comparison",comparison)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
