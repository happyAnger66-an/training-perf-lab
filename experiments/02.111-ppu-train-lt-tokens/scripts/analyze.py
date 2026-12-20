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
MODES=("addmm","addmm_graph","lt","lt_graph")
CASES=("t32","t128","t512","t1024")
STEPS=(8,32,128,248,256)
H,O=512,256
METRICS=("train","test","start","ref","norm","clipped","ratio","residual_rel")


def check(c,i,x):
    assert c in CASES and i in STEPS and x["step"]==i==x["i"]
    assert all(math.isfinite(v) and v>=0 for v in x.values())
    assert x["checked"]==O*H and x["low_self"]==0 and x["start"]>0 and x["byte_diff"]==0 and x["residual_rel"]<.05
    assert x["ref"]>0 and abs(x["norm"]/x["ref"]-1)<1.e-4
    assert abs(x["clipped"]/min(8192.,x["ref"])-1)<1.e-4
    return dict(x,ratio=x["test"]/x["start"])


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    matched=[]
    times,checks,refs,setup={},{},{},{}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        path=data/name
        M["device"](path,seeds)
        for seed in seeds:
            for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
                x=json.loads(line)
                c,m,r=x["case"],x["mode"],x["round"]
                assert x["labels_changed"]==0
                if m=="addmm" and r==1:
                    p=x["probe"]
                    assert p["query"]==0 and 1<=len(p["status"])<=p["found"]<=4
                    assert p["status"][-1]==0 and all(p["status"][:-1])
                    for (i,method),v in zip(itertools.product(STEPS,("separate","lt","addmm")),x["matched"],strict=True):
                        assert v["mode"]==method and v["i"]==i
                        assert 0<=v["res_rel"]<1 and 0<=v["dw_rel"]<1
                        if method!="separate":
                            assert v["res_rel"]<.05 and v["dw_rel"]<.05
                        assert 0<=v["res_diff"]<=int(c[1:])*O and 0<=v["dw_diff"]<=H*O
                        if method=="addmm":
                            assert v["res_diff"]==v["dw_diff"]==0
                        matched.append(dict(case=c,seed=seed,candidates=p["found"],rank=len(p["status"])-1,**v))
                key=seed,c,m,r
                assert x["seed"]==seed and key not in times and x["batch"]==256
                assert len(x["us"])==3 and all(math.isfinite(y) and y>0 for y in x["us"])
                assert len(x["wall"])==3 and all(math.isfinite(y) and y>0 for y in x["wall"])
                times[key]=dict(event=median(x["us"]),wall=median(x["wall"]))
                assert ("checks" in x)==(r==1)
                if r==1:
                    setup[seed,c,m]=x["setup_us"]
                    assert math.isfinite(x["setup_us"]) and (x["setup_us"]>0 if m.endswith("_graph") else x["setup_us"]==0)
                    for i,y in zip(STEPS,x["checks"],strict=True):
                        v=check(c,i,y)
                        checks[seed,c,m,i]=v
                        assert refs.setdefault((seed,c),v["start"])==v["start"]
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)==set(itertools.product(SEEDS,CASES,MODES,range(1,6)))
    for s,c,i in itertools.product(SEEDS,CASES,STEPS):
        for key in ("addmm","lt"):
            assert checks[s,c,key,i]==checks[s,c,key+"_graph",i]
        baseline=checks[s,c,"addmm",i]["test"]
        for m in MODES:
            v=checks[s,c,m,i]
            v["vs_addmm"]=v["test"]/baseline
            v["passed"]=int(i!=256 or (v["ratio"]<1. and v["vs_addmm"]<=1.05))
    raw,summary,accuracy,trajectory=[],[],[],[]
    for c in CASES:
        for i,m in itertools.product(STEPS,MODES):
            for seed in SEEDS:
                accuracy.append(dict(case=c,mode=m,seed=seed,**checks[seed,c,m,i]))
            values=[checks[s,c,m,i] for s in SEEDS]
            trajectory.append(dict(case=c,mode=m,i=i,**{k:median(x[k] for x in values) for k in METRICS}))
        assert all(x["passed"] for x in checks.values())
        for clock in ("event","wall"):
            v={(s,m):median(times[s,c,m,r][clock] for r in range(1,6)) for s,m in itertools.product(SEEDS,MODES)}
            for tag,members in [*BUILDS.items(),("both",BUILDS)]:
                for m in MODES:
                    v[tag,m]=median(v[j,m] for j in members)
            for tag in (*SEEDS,*BUILDS,"both"):
                row=dict(case=c,clock=clock,tag=tag)
                row.update({m+"_us":v[tag,m] for m in MODES})
                for m in ("addmm_graph","lt_graph"):
                    if tag in SEEDS:
                        row[m+"_setup_us"]=setup[tag,c,m]
                    else:
                        members=SEEDS if tag=="both" else BUILDS[tag]
                        row[m+"_setup_us"]=median(setup[j,c,m] for j in members)
                for k,a,b in (("addmm","addmm","addmm_graph"),("lt","lt","lt_graph"),
                              ("eager","addmm","lt"),("graph","addmm_graph","lt_graph")):
                    def ratio(j):
                        return v[j,a]/v[j,b]
                    row[k+"_speed"]=ratio(tag)
                    if tag=="both":
                        row[k+"_gate"]=BASE["gate"]([ratio(j) for j in BUILDS],[ratio(j) for j in SEEDS])
                (summary if tag=="both" else raw).append(row)
    for name,rows in (("matched",matched),("runs",raw),("comparison",summary),("precision",accuracy),("trajectory",trajectory)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
