"""Check staged inputs, compare paired steady-state timings and holdout errors."""
import itertools
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.125-ppu-train-pad/scripts/analyze.py"))
BASE,BUILDS,SEEDS,write,STEPS,TAIL,LAST=(M[k] for k in ("BASE","BUILDS","SEEDS","write","STEPS","TAIL","LAST"))
CASES=("t512","p1024","d1024")


def check(c,i,x):
    assert 512<=int(c[1:])<=1024
    return M["check"]("t512" if c=="t512" else "p1024",i,x)


def analyze(data,dest,cases=CASES,identical=(("p1024","d1024"),)):
    if not __debug__:
        raise RuntimeError("assertions required")
    times,points,history={},{},{}
    for name,seeds in zip(("measure","replicate"),BUILDS.values()):
        path=data/name
        M["M"]["device"](path,seeds)
        for seed in seeds:
            for line in (path/f"run-{seed}.jsonl").read_text().splitlines():
                x=json.loads(line)
                c,r=x["case"],x["round"]
                key=seed,c,r
                assert x["seed"]==seed and key not in times and x["batch"]==LAST
                assert x["mode"]=="lt" and ("checks" in x)==(r==1)
                assert x["labels_changed"]==x["inputs_changed"]==x["tail_nonzero"]==0
                for k in ("us","wall"):
                    assert len(x[k])==3 and all(math.isfinite(y) and y>0 for y in x[k])
                times[key]=dict(event=median(x["us"]),wall=median(x["wall"]))
                if r!=1:
                    continue
                p=x["probe"]
                assert p["query"]==0 and 1<=len(p["status"])<=p["found"]<=4
                assert p["status"][-1]==0 and all(p["status"][:-1])
                assert 0<x["setup_us"]<math.inf
                history[seed,c]=x["checks"]
                for i,y in zip(STEPS,x["checks"],strict=True):
                    points[seed,c,i]=dict(**check(c,i,y),**y["lt"])
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)==set(itertools.product(SEEDS,cases,range(1,6)))
    runs,comparison,accuracy,tail=[],[],[],[]
    for seed in SEEDS:
        for a,b in identical:
            assert history[seed,a]==history[seed,b]
        for k in ("label","start"):
            assert len({v[k] for (s,c,i),v in points.items() if s==seed})==1
    for c in cases:
        for s,i in itertools.product(SEEDS,STEPS):
            accuracy.append(dict(case=c,mode="lt",seed=s,**points[s,c,i]))
        for s in SEEDS:
            row=dict(case=c,seed=s)
            for k in ("train","test","oracle","master","dw_rel","delta"):
                row[k]=median(points[s,c,i][k] for i in TAIL)
                row[k+"_ratio"]=median(points[s,cases[0],i][k] for i in TAIL)/row[k]
            tail.append(row)
    for clock in ("event","wall"):
        v={(s,c):median(times[s,c,r][clock] for r in range(1,6)) for s,c in itertools.product(SEEDS,cases)}
        for tag,members in [*BUILDS.items(),("both",BUILDS)]:
            for c in cases:
                v[tag,c]=median(v[j,c] for j in members)
        for c in cases:
            def speed(tag):
                return v[tag,cases[0]]/v[tag,c]
            for tag in (*SEEDS,*BUILDS,"both"):
                row=dict(case=c,clock=clock,tag=tag,us=v[tag,c],speed=speed(tag),
                         delta_us=v[tag,c]-v[tag,cases[0]],rows_s=512.e6/v[tag,c])
                if tag=="both":
                    q=[x["test_ratio"] for x in tail if x["case"]==c]
                    row.update(a=speed("a"),b=speed("b"),
                               gate=BASE["gate"]([speed(j) for j in BUILDS],[speed(j) for j in SEEDS]),
                               min_ratio=min(q),max_ratio=max(q),close=int(min(q)>=.95 and max(q)<=1.05))
                (comparison if tag=="both" else runs).append(row)
    for name,rows in (("runs",runs),("comparison",comparison),("precision",accuracy),("tail",tail)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
