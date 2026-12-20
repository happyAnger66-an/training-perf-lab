"""Verify complete sequence coverage and replay per-step timing and accuracy."""
import itertools
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.45-ppu-dw-norm/scripts/analyze.py"))
BASE,BUILDS,SEEDS,write=(M[k] for k in ("BASE","BUILDS","SEEDS","write"))
MODES=("base","both","join","table","combo")
CASES=("cold","warm")
STEPS=(1,2,8,32,128)
T,H,O=128,512,256
METRICS=("norm_rel","scale_rel","g_rel","w_rel","m_rel","v_rel","delta_rel","w_max","low_diff")


def check(c,i,x):
    assert c in CASES and i in STEPS
    assert all(math.isfinite(v) and v>=0 for v in x.values())
    assert x["i"]==i and x["step"]==i+(127 if c=="warm" else 0)
    assert x["checked"]==O*H and x["low_self"]==0 and x["low_diff"]<=O*H
    assert x["ref"]>0 and 0<x["scale"]<=1
    assert x["ideal"]==min(1.,8192./(x["ref"]+1.e-6))
    v=dict(x,norm_rel=abs(x["norm"]/x["ref"]-1),scale_rel=abs(x["scale"]/x["ideal"]-1))
    return dict(v,passed=int(max(v[k] for k in METRICS[:6])<=1e-4 and v["delta_rel"]<=1e-3))


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    times,checks,refs={},{},{}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        path=data/name
        M["device"](path,seeds)
        for seed in seeds:
            for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
                x=json.loads(line)
                c,m,r=x["case"],x["mode"],x["round"]
                key=seed,c,m,r
                assert x["seed"]==seed and key not in times and x["batch"]==128
                assert len(x["us"])==3 and all(math.isfinite(y) and y>0 for y in x["us"])
                times[key]=median(x["us"])
                assert ("checks" in x)==(r==1)
                if r==1:
                    for i,y in zip(STEPS,x["checks"],strict=True):
                        v=check(c,i,y)
                        checks[seed,c,m,i]=v
                        assert refs.setdefault((seed,i),v["ref"])==v["ref"]
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)==set(itertools.product(SEEDS,CASES,MODES,range(1,6)))
    for s,c,m,i in itertools.product(SEEDS,CASES,MODES[2:],STEPS):
        assert checks[s,c,m,i]==checks[s,c,"both",i]
    raw,summary,accuracy,trajectory=[],[],[],[]
    for c in CASES:
        for i,m in itertools.product(STEPS,MODES):
            for seed in SEEDS:
                accuracy.append(dict(case=c,mode=m,seed=seed,**checks[seed,c,m,i]))
            values=[checks[s,c,m,i] for s in SEEDS]
            trajectory.append(dict(case=c,mode=m,i=i,**{k:median(x[k] for x in values) for k in METRICS},
                                   wins=sum(checks[s,c,m,i]["w_rel"]<checks[s,c,"base",i]["w_rel"] for s in SEEDS)))
        v={(seed,m):median(times[seed,c,m,r] for r in range(1,6)) for seed,m in itertools.product(SEEDS,MODES)}
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for m in MODES:
                v[tag,m]=median(v[j,m] for j in members)
        for tag in (*SEEDS,*BUILDS,"both"):
            row=dict(case=c,tag=tag)
            row.update({m+"_us":v[tag,m] for m in MODES})
            for k,a,b in [(m,"both",m) for m in MODES if m!="both"]+[("base_over_combo","base","combo")]:
                def ratio(j):
                    return v[j,a]/v[j,b]
                row[k+"_speed"]=ratio(tag)
                if tag=="both":
                    row[k+"_gate"]=BASE["gate"]([ratio(j) for j in BUILDS],[ratio(j) for j in SEEDS])
            (summary if tag=="both" else raw).append(row)
    for name,rows in (("runs",raw),("comparison",summary),("precision",accuracy),("trajectory",trajectory)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
