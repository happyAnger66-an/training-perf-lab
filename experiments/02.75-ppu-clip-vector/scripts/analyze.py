"""Verify raw inputs, preserve paired precision references and replay timing gates."""
import itertools
import json
import math
from pathlib import Path
from runpy import run_path
from statistics import median
import struct

ROOT=Path(__file__).resolve().parents[1]
M=run_path(str(ROOT.parent/"02.45-ppu-dw-norm/scripts/analyze.py"))
BASE,BUILDS,SEEDS,write=(M[k] for k in ("BASE","BUILDS","SEEDS","write"))
MODES=("base","both64","guarded","wide8","wide16")
# Values are chosen near BF16 boundaries; this is a stress set, not a frequency estimate.
LAYOUTS={"packed":(1,29377090,8192),"isolated":(1,29377090,8192),
         "tie3":(3,16646905,0),"tie17":(17,16646907,0),"control":(3,16646649,0)}
CASES=("mixed","equal",*LAYOUTS)
REFS={k:math.sqrt(v*v*n+b*b) for k,(v,n,b) in LAYOUTS.items()}
REFS.update(mixed=2967668.1814515586,equal=5932945.116154034)
FIELDS=("ref","norm","scale","ideal32","vs32","vs64","double_round","actual_bad","checked","near")


def stages(case):
    return ("post","chain") if case in ("mixed","equal") else ("post",)


def f32(x):
    return struct.unpack("f",struct.pack("f",x))[0]


def check(x):
    c,m=x["case"],x["mode"]
    assert c in CASES and m in MODES and x["stage"] in stages(c)
    assert x["ref"]==REFS[c] and x["checked"]==8192*4096 and x["actual_bad"]==0
    ideal=min(1.,8192./(x["ref"]+1e-6))
    assert x["ideal32"]==f32(ideal)
    assert 0<x["scale"]<=1 and abs(x["scale"]/ideal-1)<=1e-5 and abs(x["norm"]/x["ref"]-1)<=1e-5
    a,b,d=x["vs32"],x["vs64"],x["double_round"]
    assert all(type(y) is int and 0<=y<=x["checked"] for y in (a,b,d))
    assert abs(a-b)<=d<=a+b
    if m in ("guarded","wide8","wide16"):
        assert x["scale"]==x["ideal32"] and b==0 and a==d
    elif x["scale"]==x["ideal32"]:
        assert a==0 and b==d
    assert d<=x["near"]<=x["checked"]
    return {k:x[k] for k in FIELDS}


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
                c,m,s,i=x["case"],x["mode"],x["stage"],x["round"]
                key=seed,c,m,s,i
                assert x["seed"]==seed and key not in times and x["batch"]==2
                assert len(x["us"])==7 and all(math.isfinite(y) and y>0 for y in x["us"])
                times[key]=median(x["us"])
                if i==1:
                    v=check(x)
                    assert checks.setdefault((c,m),v)==v
                    assert refs.setdefault(c,v["double_round"])==v["double_round"]
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)=={(seed,c,m,s,i) for c in CASES for s in stages(c) for seed,m,i in
                        itertools.product(SEEDS,MODES,range(1,6))}
    raw,summary,accuracy=[],[],[]
    for c in CASES:
        for m in MODES:
            accuracy.append(dict(case=c,mode=m,**checks[c,m]))
        for s in stages(c):
            v={(seed,m):median(times[seed,c,m,s,i] for i in range(1,6)) for seed,m in itertools.product(SEEDS,MODES)}
            for tag,members in [*BUILDS.items(),("both",BUILDS)]:
                for m in MODES:
                    v[tag,m]=median(v[j,m] for j in members)
            for tag in (*SEEDS,*BUILDS,"both"):
                row=dict(case=c,stage=s,tag=tag)
                row.update({m+"_us":v[tag,m] for m in MODES})
                for m in MODES[1:]:
                    def ratio(j):
                        return v[j,MODES[0]]/v[j,m]
                    row[m+"_speed"]=ratio(tag)
                    if tag=="both":
                        row[m+"_gate"]=BASE["gate"]([ratio(j) for j in BUILDS],[ratio(j) for j in SEEDS])
                for m in ("wide8","wide16"):
                    def relative(j):
                        return v[j,"guarded"]/v[j,m]
                    row[m+"_relative"]=relative(tag)
                    if tag=="both":
                        row[m+"_result"]=BASE["gate"]([relative(j) for j in BUILDS],[relative(j) for j in SEEDS])
                (summary if tag=="both" else raw).append(row)
    for name,rows in (("runs",raw),("comparison",summary),("precision",accuracy)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
