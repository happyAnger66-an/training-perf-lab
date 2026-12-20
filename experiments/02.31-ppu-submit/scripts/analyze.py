"""Measure order switching under identical inputs. Keep marker and kernel times separate."""
import json
from math import ceil,isfinite
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
TRACE=run_path(str(ROOT.parent/"02.28-ppu-gradient-trace/scripts/analyze.py"))
BASE,end,assign=(TRACE[k] for k in ("BASE","end","assign"))
MODES=("same","wait","late","fence")
SEEDS=(42,142)
SHAPES=((1024,2048),(1024,8192))


def p95(values):
    return sorted(values)[ceil(.95*len(values))-1]


def metrics(events,t,mode):
    first,tail=[e for e in events if e.get("name","").startswith("relu_grad")]
    g,x,w,_=assign([e for e in events if e not in (first,tail)],t,"front")
    assert first["start"]>=end(x[0][-1]) and tail["start"]>=end(x[1][-1])
    assert end(tail)<=w[0]["start"] and tail["lane"]==w[0]["lane"]
    if mode=="same":
        assert first["lane"]==g[0][0]["lane"]
    else:
        assert first["lane"] not in {w[0]["lane"],g[0][0]["lane"]}
    if mode in ("same","fence"):
        assert end(first)<=g[1][0]["start"]
    delta=first["start"]-g[1][0]["start"]
    return dict(order="g2" if delta>0 else "relu" if delta<0 else "tie",
                relu_minus_g2=delta,gap=first["start"]-end(x[0][-1]),
                relu_us=first["us"],use_us=end(first)-end(g[0][-1]),
                trace_us=max(end(w[-1]),end(first))-g[0][0]["start"])


def parse(path):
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
        key=t,l,mode,r["seed"]
        assert (t,l) in SHAPES and mode in MODES and key not in results
        assert r["seed"] in SEEDS and r["version"]==130000 and r["calls"]==32
        assert r["h"]==4096 and r["o"]==8192 and r["checked_dw"]==4096*8192 and r["checked_dx"]==4*t*4096
        assert r["policy_id"]==MODES.index(mode) and r["checked_dz"]==r["checked_dx"]
        es=r["events"]
        assert es[0]["start"]==0 and all(isfinite(e["us"]) and e["us"]>0 and isfinite(e["start"]) for e in es)
        assert all(a["start"]<=b["start"] for a,b in zip(es,es[1:]))
        n=len(es)//32
        assert n>0 and n*32==len(es)
        groups=[es[j:j+n] for j in range(0,len(es),n)]
        assert all(max(map(end,a))<=b[0]["start"] for a,b in zip(groups,groups[1:]))

        assert len(r["before"])==len(r["after"])==8 and len(r["during"])==32
        for v in r["before"]+r["during"]+r["after"]:
            g1,g4,dx,used,dw=v
            assert all(isfinite(y) for y in v) and 0<g1<dx<g4<dw and dx<used
        outside=[(max(a[3:])+max(b[3:]))/2 for a,b in zip(r["before"],r["after"])]
        results[key]=([metrics(e,t,mode) for e in groups],median(outside))
    assert len(results)==len(SHAPES)*len(MODES)*len(SEEDS)
    return results


def describe(samples):
    return dict(calls=len(samples),g2=sum(v["order"]=="g2" for v in samples),
                relu=sum(v["order"]=="relu" for v in samples),
                ties=sum(v["order"]=="tie" for v in samples),
                gap50=median(v["gap"] for v in samples),gap95=p95([v["gap"] for v in samples]),
                use50=median(v["use_us"] for v in samples),trace50=median(v["trace_us"] for v in samples))


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    runs={k:parse(data/d) for k,d in (("a","measure"),("b","replicate"))}
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    raw,groups,summary,order=[],[],[],[]
    for t,l in SHAPES:
        for mode in MODES:
            all_rows=[]
            dims=dict(t=t,l=l,mode=mode)
            base,variant,ratios=[],[],[]
            for tag,run in runs.items():
                a,b=[],[]
                for s in SEEDS:
                    rows,total=run[t,l,mode,s]
                    a.append(run[t,l,"wait",s][1])
                    b.append(total)
                    ratios.append(a[-1]/total)
                    all_rows.extend(rows)
                    groups.append(dict(**dims,tag=tag,seed=s,**describe(rows),total_us=total))
                    raw.extend(dict(**dims,tag=tag,seed=s,call=i,**v) for i,v in enumerate(rows,1))
                base.append(median(a))
                variant.append(median(b))
            summary.append(dict(**dims,**describe(all_rows),total_us=median(variant),
                                ratio_vs_wait=median(base)/median(variant),
                                gate=BASE["gate"]([a/b for a,b in zip(base,variant)],ratios)))
            for kind in ("g2","relu","tie"):
                values=[x["gap"] for x in all_rows if x["order"]==kind]
                if values:
                    order.append(dict(**dims,first=kind,n=len(values),minimum=min(values),
                                      median=median(values),p95=p95(values),maximum=max(values)))
    for name,rows in (("calls",raw),("groups",groups),("comparison",summary),("order",order)):
        BASE["write"](dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
