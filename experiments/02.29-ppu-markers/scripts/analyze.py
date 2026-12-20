"""Pair event and kernel milestones within the exact same execution."""
import json
from math import isfinite
from pathlib import Path
from runpy import run_path

ROOT=Path(__file__).resolve().parents[1]
TRACE=run_path(str(ROOT.parent/"02.28-ppu-gradient-trace/scripts/analyze.py"))
BASE,SHAPES,center,end,assign=(TRACE[k] for k in ("BASE","SHAPES","center","end","assign"))
MODES=("head","front","full")


def compare(events,t,mode,before,during,after):
    g,x,w,_=assign(events,t,mode)
    for v in (before,during,after):
        assert len(v)==5 and all(isfinite(a) and a>0 for a in v)
        g1,g4,first,last,dw=v
        assert g1<g4<last<dw and g1<first<=last
    first_span=end(x[0][-1])-end(g[0][-1])
    whole=end(w[-1])-end(g[0][-1])
    event_span=during[2]-during[0]
    return dict(first_before=before[2],first_during=during[2],first_after=after[2],
                profile_shift=during[2]-(before[2]+after[2])/2,
                g1_to_dx_event=event_span,g1_to_dx_kernel=first_span,
                first_gap=event_span-first_span,
                g1_to_dw_event=during[4]-during[0],g1_to_dw_kernel=whole,
                end_gap=during[4]-during[0]-whole,
                g4_gap=during[1]-during[0]-(end(g[-1][-1])-end(g[0][-1])))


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
            for name in ("first_gap","profile_shift","end_gap","g4_gap"):
                row[name+"_gate"]=gate(med["a"][name],med["b"][name])
            comparison.append(row)
    for name,rows in (("calls",raw),("builds",summary),("comparison",comparison)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
