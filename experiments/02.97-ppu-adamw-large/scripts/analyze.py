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
MODES=("native","base","both","join","table","combo")
CASES=("gauss","outlier","small")
T,H,O=512,4096,4096


def stages(case):
    return ("post","chain")


FIELDS=("low_diff","low_self","paired","checked","dot_error","ref","norm","scale","ideal","actual_max","rel_l2","max_abs","fp32_diff","unused_copy","step",
        "w_rel","w_max","m_rel","m_max","v_rel","v_max","delta_rel","delta_max")


def check(x):
    c,m=x["case"],x["mode"]
    assert c in CASES and m in MODES and x["stage"] in stages(c)
    assert all(math.isfinite(x[k]) and x[k]>=0 for k in FIELDS)
    assert x["checked"]==O*H and x["unused_copy"]==1 and x["dot_error"]<1.e-5
    assert x["fp32_diff"]<=O*H and 0<x["scale"]<=1
    ideal=min(1.,8192./(x["ref"]+1e-6))
    assert x["ideal"]==ideal and (ideal==1)==(c in ("small","zero"))
    assert x["step"]==128 and x["low_self"]==0 and x["low_diff"]<=O*H
    assert x["paired"]==int(m in ("join","table","combo"))
    norm_err=abs(x["norm"]-x["ref"])/max(1.,x["ref"])
    scale_err=abs(x["scale"]/ideal-1)
    return dict(**{k:x[k] for k in FIELDS},norm_err=norm_err,scale_err=scale_err,
                passed=int(max(norm_err,scale_err,x["rel_l2"],x["m_rel"],x["v_rel"],x["w_rel"])<=1e-4
                           and x["delta_rel"]<=1e-3))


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
                assert x["seed"]==seed and key not in times and x["batch"]==1
                assert len(x["us"])==7 and all(math.isfinite(y) and y>0 for y in x["us"])
                times[key]=median(x["us"])
                if i==1:
                    v=check(x)
                    assert checks.setdefault((seed,c,m),v)==v
                    assert refs.setdefault((seed,c),v["ref"])==v["ref"]
    for f in ("sdk.txt","compiler.txt"):
        assert (data/"measure"/f).read_bytes()==(data/"replicate"/f).read_bytes()
    assert set(times)=={(seed,c,m,s,i) for c in CASES for s in stages(c) for seed,m,i in
                        itertools.product(SEEDS,MODES,range(1,6))}
    raw,summary,accuracy=[],[],[]
    for c in CASES:
        for m in MODES:
            for seed in SEEDS:
                accuracy.append(dict(case=c,mode=m,seed=seed,**checks[seed,c,m]))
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
                for ref in ("base","both"):
                    def relative(j):
                        return v[j,ref]/v[j,"combo"]
                    row[ref+"_over_combo"]=relative(tag)
                    if tag=="both":
                        row[ref+"_gate_combo"]=BASE["gate"]([relative(j) for j in BUILDS],[relative(j) for j in SEEDS])
                (summary if tag=="both" else raw).append(row)
    for name,rows in (("runs",raw),("comparison",summary),("precision",accuracy)):
        write(dest/(name+".csv"),rows)


if __name__=="__main__":
    analyze(ROOT/"data",ROOT/"reports")
