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
MODES=("separate","lt")
CASES=("t512","p1024")
STEPS=(8,32,128,256,512,640,672,704,736,768)
LAST=STEPS[-1]
TAIL=STEPS[-5:]
METRICS=("oracle","label","master","teacher_gap","train","test","delta","weight_gap","zero","dw_abs","dw_rel","res_abs","res_rel","ref","exact")


def check(c,i,x):
    assert c in CASES and x["i"]==i==x["step"] and i in STEPS
    assert x["checked"]==512*256 and x["byte_diff"]==x["low_self"]==0
    assert x["start"]>0 and x["exact"]>0
    assert math.isclose(x["norm"],x["ref"],rel_tol=1e-4,abs_tol=1.e-10)
    assert math.isclose(x["clipped"],min(8192.,x["ref"]),rel_tol=1e-4,abs_tol=1.e-10)
    for mode in MODES:
        v=x[mode]
        assert 0<=v["zero"]<=1
        assert math.isclose(v["dw_abs"],x["exact"]*v["dw_rel"],rel_tol=1.e-10)
        assert all(math.isfinite(y) and y>=0 for y in v.values())
    main={k:v for k,v in x.items() if k not in MODES}
    assert all(math.isfinite(v) and (k=="cross" or v>=0) for k,v in main.items())
    assert math.isclose(x["test"],x["oracle"]+x["label"]+x["cross"],rel_tol=1e-9,abs_tol=1e-13)
    return main


def analyze(data,dest):
    if not __debug__:
        raise RuntimeError("assertions required")
    times,points,paired,setup={},{},[],{}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        path=data/name
        M["device"](path,seeds)
        for seed in seeds:
            for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
                x=json.loads(line)
                c,m,r=x["case"],x["mode"],x["round"]
                key=seed,c,m,r
                assert x["seed"]==seed and key not in times and x["batch"]==LAST
                assert x["labels_changed"]==0 and ("checks" in x)==(r==1)
                for k in ("us","wall"):
                    assert len(x[k])==3 and all(math.isfinite(y) and y>0 for y in x[k])
                times[key]=dict(event=median(x["us"]),wall=median(x["wall"]))
                if r!=1:
                    continue
                p=x["probe"]
                assert p["query"]==0 and 1<=len(p["status"])<=p["found"]<=4
                assert p["status"][-1]==0 and all(p["status"][:-1])
                setup[seed,c,m]=x["setup_us"]
                assert 0<x["setup_us"]<math.inf
                for i,y in zip(STEPS,x["checks"],strict=True):
                    v=check(c,i,y)
                    points[seed,c,m,i]=dict(**v,**y[m])
                    for method in MODES:
                        paired.append(dict(case=c,seed=seed,i=i,trajectory=m,method=method,
                                           exact=y["exact"],**y[method]))
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)==set(itertools.product(SEEDS,CASES,MODES,range(1,6)))
    runs,comparison,accuracy,trajectory,tail=[],[],[],[],[]
    for seed in SEEDS:
        for k in ("label","start"):
            assert len({v[k] for (s,c,m,i),v in points.items() if s==seed})==1
    for c in CASES:
        for i,m in itertools.product(STEPS,MODES):
            values=[points[s,c,m,i] for s in SEEDS]
            for seed,v in zip(SEEDS,values):
                for k in ("start","weight_gap"):
                    assert v[k]==points[seed,c,MODES[0],i][k]
                accuracy.append(dict(case=c,mode=m,seed=seed,**v))
            trajectory.append(dict(case=c,mode=m,i=i,**{k:median(v[k] for v in values) for k in METRICS}))
        rows=[]
        for s in SEEDS:
            row=dict(case=c,seed=s)
            for k in METRICS:
                for m in MODES:
                    row[m+"_"+k]=median(points[s,c,m,i][k] for i in TAIL)
            for k in ("train","test","oracle","master"):
                row[k+"_ratio"]=row[MODES[0]+"_"+k]/row[MODES[1]+"_"+k]
            rows.append(row)
        tail.extend(rows)
        for clock in ("event","wall"):
            v={(s,m):median(times[s,c,m,r][clock] for r in range(1,6)) for s,m in itertools.product(SEEDS,MODES)}
            for tag,members in [*BUILDS.items(),("both",BUILDS)]:
                for m in MODES:
                    v[tag,m]=median(v[j,m] for j in members)
            def ratio(tag):
                return v[tag,MODES[0]]/v[tag,MODES[1]]
            for tag in (*SEEDS,*BUILDS,"both"):
                row=dict(case=c,clock=clock,tag=tag)
                row.update({m+"_us":v[tag,m] for m in MODES})
                row["speed"]=ratio(tag)
                if tag=="both":
                    row["gate"]=BASE["gate"]([ratio(j) for j in BUILDS],[ratio(j) for j in SEEDS])
                    row.update({k:median(y[k] for y in rows) for k in rows[0] if k not in ("case","seed")})
                    q=[y["test_ratio"] for y in rows]
                    row.update(min_ratio=min(q),max_ratio=max(q),
                               quality="lower" if min(q)>1.05 else "higher" if max(q)<.95 else "mixed")
                (comparison if tag=="both" else runs).append(row)
    pad=[]
    for m in MODES:
        for clock in ("event","wall"):
            v={(row["tag"],row["case"]):row[m+"_us"] for row in runs+comparison if row["clock"]==clock}
            def speed(j):
                return v[j,"t512"]/v[j,"p1024"]
            mse={(r["seed"],r["case"]):r[m+"_test"] for r in tail}
            q=[mse[s,"t512"]/mse[s,"p1024"] for s in SEEDS]
            pad.append(dict(mode=m,clock=clock,base=v["both","t512"],padded=v["both","p1024"],
                            speed=speed("both"),a=speed("a"),b=speed("b"),
                            gate=BASE["gate"]([speed(j) for j in BUILDS],[speed(j) for j in SEEDS]),
                            min_mse_ratio=min(q),max_mse_ratio=max(q),median_mse_ratio=median(q)))
    for name,rows in (("padding",pad),("runs",runs),("comparison",comparison),("precision",accuracy),
                      ("trajectory",trajectory),("tail",tail),("matched",paired)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
